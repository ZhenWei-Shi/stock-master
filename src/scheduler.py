"""
自动化调度器（Agent Scheduler）

运行方式：
  python scheduler.py                  # 前台运行，Ctrl+C 停止
  python scheduler.py --telegram       # 开启 Telegram 通知

交易日程（美东时间 ET）：
  09:00  宏观快照    — 生成当日宏观否决快照（供全天读取）
  （09:45开盘扫描、15:30收盘前扫描已于2026-09-30停用，见NINE_GATE_AS_SIGNAL处说明）
  10:00/11:00/12:00/13:00/14:05/15:00
         盘中加密检查 — 刷新宏观快照 + 检查止损/目标是否触发
         （2026-07 修复：原来只在12:00查一次，间隔太长导致止损滑点过大）
  14:00  13D/G 午后监控
  16:05  每日报告    — 生成 P&L 报告，更新 Kelly 参数

数据成本：
  yfinance日线数据 — 免费，适合3-10天摆动交易
  LLM API        — 当前系统0消耗（全部确定性规则）
  服务器          — DigitalOcean/AWS t2.micro ≈ $6-8/月
"""

import time
import json
import argparse
import threading
from datetime import datetime, timedelta
import pytz
import requests
import os
import sys

# 把项目根目录加入路径（服务器上用）
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.trading_agent import run_scan, run_monitor, daily_report
from src.paper_trading  import mark_to_market, performance_report

ET = pytz.timezone("America/New_York")

# ── 配置（从环境变量读取，安全不暴露 key）────────────────────
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID   = os.getenv("TELEGRAM_CHAT_ID",   "")

DEFAULT_WATCHLIST = [
    "NVDA", "AMD", "AAPL", "MSFT", "META",
    "TSLA", "GOOGL", "AMZN", "AVGO", "ORCL",
    "AXTI", "AAOI", "COHR", "LITE", "VRT", "CEG",
]

_CONFIG_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "scheduler_config.json")

# 2026-09-29：九关降级为风控层（回测证明其信号类gate与随机入场无差别，见wiki
# stock-master/overview"核心策略诊断"）。False时09:45/15:30扫描只记录scan_log，
# 不根据GO自动开模拟仓、不推送GO/高分否决提醒；已有持仓仍由monitor_cycle管理止损。
# 开仓前的风控检查改用 src/risk_layer.py。
# 2026-09-30用户决定停掉09:45/15:30定时扫描：九关技术面之外的部分评估后也无可测价值
# （PR#31），扫描结果没有下游使用者；风控层由各策略开仓前按需调用，不依赖扫描。
# full_scan_cycle保留给命令行手动运行。
NINE_GATE_AS_SIGNAL = False

# 高分但被硬门否决的可见性阈值（仅推送提示，不触发任何交易/评分逻辑）。
# 2026-09-21复盘：META当天动态watchlist命中后score达91，但trend死叉一票
# 否决ABORT，而当时只推送GO信号，这条高分记录被扫描日志吞掉，用户完全没
# 看到。远高于go_threshold(65)但仍ABORT，说明卡在单一硬门，值得人工看一眼。
HIGH_SCORE_VETO_THRESHOLD = 80


# ─────────────────────────────────────────────────────────────
# Telegram 通知（免费，无需付费 API）
# ─────────────────────────────────────────────────────────────

def send_telegram(msg: str) -> bool:
    """
    发送 Telegram 消息。

    设置方法（免费）：
      1. Telegram 搜索 @BotFather，创建 bot，获取 TOKEN
      2. 给 bot 发任意消息，访问：
         https://api.telegram.org/bot<TOKEN>/getUpdates
         找到 chat.id
      3. 设置环境变量：
         TELEGRAM_BOT_TOKEN=你的token
         TELEGRAM_CHAT_ID=你的chat_id
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print(f"[Telegram] 未配置（消息：{msg[:50]}...）")
        return False
    try:
        url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
        resp = requests.post(url, json={
            "chat_id":    TELEGRAM_CHAT_ID,
            "text":       msg,
            "parse_mode": "HTML",
        }, timeout=10)
        return resp.status_code == 200
    except Exception as e:
        print(f"[Telegram] 发送失败：{e}")
        return False


def notify_go_signal(ticker: str, price: float, score: int,
                      verdict: str, entry_plan: dict = None):
    """发送 GO 信号通知。"""
    msg = (
        f"🚀 <b>交易信号</b>\n"
        f"股票：<b>{ticker}</b> @ ${price:.2f}\n"
        f"评分：{score}/100 | 结论：{verdict}\n"
    )
    if entry_plan:
        msg += (
            f"入场：${entry_plan.get('entry_price', price):.2f}\n"
            f"止损：${entry_plan.get('stop_loss', 0):.2f}\n"
            f"目标：${entry_plan.get('target_1', 0):.2f}\n"
            f"仓位：{entry_plan.get('shares', 0)}股 "
            f"(${entry_plan.get('position_usd', 0):.0f})\n"
            f"模式：{entry_plan.get('trade_type', '摆动')}\n"
        )
    msg += f"\n📊 /api/debate-with-cold?ticker={ticker}"
    send_telegram(msg)


def notify_stop_loss(ticker: str, pnl: float, reason: str = "自动止损"):
    """止损/超时强制平仓触发通知。reason 区分具体原因（2026-09-16新增time_stop场景）。"""
    emoji = "🔴" if pnl < 0 else "🟢"
    send_telegram(
        f"{emoji} <b>{reason}平仓</b>\n"
        f"股票：{ticker}\n"
        f"P&L：${pnl:.2f} ({'亏损' if pnl < 0 else '盈利'})\n"
        f"{reason}已执行"
    )


def notify_daily_report(report: dict):
    """每日报告通知。"""
    perf = report.get("performance", {})
    summ = perf.get("summary", {})
    risk = perf.get("risk_metrics", {})

    msg = (
        f"📈 <b>每日报告</b>  {report.get('report_date', '')}\n\n"
        f"账户总值：${summ.get('current_value', 0):,.2f}\n"
        f"总P&L：${summ.get('total_pnl', 0):+.2f} "
        f"({summ.get('total_pnl_pct', 0):+.1f}%)\n"
        f"胜率：{summ.get('win_rate', 0):.0f}% | "
        f"交易次数：{summ.get('total_trades', 0)}\n"
        f"Sharpe：{risk.get('sharpe_ratio', 0):.2f} | "
        f"最大回撤：{risk.get('max_drawdown_pct', 0):.1f}%\n"
    )

    # 当前持仓明细
    positions = report.get("open_positions_detail", [])
    if positions:
        msg += "\n📂 <b>当前持仓</b>\n"
        for p in positions[:5]:
            pnl = p.get("unrealized_pnl", 0)
            pct = p.get("unrealized_pct", 0)
            emoji = "🟢" if pnl >= 0 else "🔴"
            msg += (
                f"{emoji} <b>{p['ticker']}</b> {p['shares']}股\n"
                f"  现价 ${p['current_price']:.2f}  入场 ${p['entry_price']:.2f}\n"
                f"  止损 ${p['stop_loss']:.2f}  目标 ${p['target']:.2f}\n"
                f"  未实现 ${pnl:+.2f} ({pct:+.1f}%)\n"
            )
            if p.get("alert"):
                msg += f"  {p['alert']}\n"
    elif report.get("open_positions", 0) == 0:
        msg += "\n📂 当前无持仓\n"

    if risk.get("circuit_breaker"):
        msg += "\n⚠️ 熔断警示中（回撤/连续亏损超阈值），不再自动拦截开仓，请自行评估仓位"

    kelly = perf.get("kelly", {})
    if kelly.get("half_kelly_usd"):
        msg += f"\n💡 Kelly建议单仓：${kelly['half_kelly_usd']:.0f}"

    send_telegram(msg)


# ─────────────────────────────────────────────────────────────
# 实时新闻预筛（扫描前运行）
# ─────────────────────────────────────────────────────────────

def news_prefilter(tickers: list) -> dict:
    """
    扫描前对股票做新闻情绪预筛，过滤掉有重大负面新闻的标的。

    数据源：yfinance.news（有几小时延迟，适合摆动策略）
    如需实时：升级到 Benzinga API ($49/月) 或 Newsfilter ($19/月)

    返回：
      passed  — 无明显负面新闻，进入技术分析
      blocked — 重大负面新闻，本次跳过
      neutral — 无足够数据，按正常流程
    """
    import yfinance as yf

    passed  = []
    blocked = []
    neutral = []

    # 极度负面词（可能引发股价大跌）
    HARD_BLOCK_KEYWORDS = [
        "fraud", "sec investigation", "delisted", "bankruptcy",
        "doj", "criminal", "restatement", "accounting irregularities",
        "going concern", "subpoena", "class action",
    ]
    # 轻度负面词（仅警告，不封锁）
    SOFT_WARN_KEYWORDS = [
        "downgrade", "miss", "disappointing", "guidance cut",
        "layoff", "recall", "competition", "margin pressure",
    ]

    for ticker in tickers:
        try:
            tk    = yf.Ticker(ticker)
            news  = tk.news or []
            if not news:
                neutral.append(ticker)
                continue

            # 只看最近 48 小时内的新闻
            recent = []
            cutoff = datetime.now(ET).timestamp() - 48 * 3600
            for n in news[:10]:
                if n.get("providerPublishTime", 0) >= cutoff:
                    recent.append(n)

            if not recent:
                neutral.append(ticker)
                continue

            # 合并标题文本
            all_text = " ".join(
                (n.get("title", "") + " " + n.get("summary", "")).lower()
                for n in recent
            )

            hard_hit = [k for k in HARD_BLOCK_KEYWORDS if k in all_text]
            if hard_hit:
                blocked.append({
                    "ticker":  ticker,
                    "reason":  f"重大负面新闻：{', '.join(hard_hit)}",
                    "news_count": len(recent),
                })
            else:
                soft_hit = [k for k in SOFT_WARN_KEYWORDS if k in all_text]
                passed.append({
                    "ticker":  ticker,
                    "warning": f"轻度负面词：{', '.join(soft_hit)}" if soft_hit else None,
                    "news_count": len(recent),
                })

        except Exception:
            neutral.append(ticker)

    return {
        "passed":  [p["ticker"] for p in passed],
        "blocked": blocked,
        "neutral": neutral,
        "warnings": {p["ticker"]: p["warning"] for p in passed if p.get("warning")},
    }


# ─────────────────────────────────────────────────────────────
# 完整扫描流程（含新闻预筛 + 通知）
# ─────────────────────────────────────────────────────────────

def full_scan_cycle(watchlist: list, account: float, mode: str = "paper",
                    use_telegram: bool = True):
    """
    完整扫描周期：
      1. 新闻预筛 → 过滤重大负面新闻股票
      2. 技术+基本面扫描（cold_decision + debate）
      3. GO信号自动开模拟仓
      4. Telegram 推送信号通知
    """
    now = datetime.now(ET).strftime("%Y-%m-%d %H:%M ET")

    # 用账本里的真实净值覆盖启动参数里的静态数字（原逻辑一直显示--account
    # 命令行默认值，即便实盘已产生盈亏，日志和推送都还显示开户原始金额）
    try:
        from src.paper_trading import list_positions
        live_value = list_positions(mode).get("account", {}).get("current_value")
        if live_value:
            account = live_value
    except Exception:
        pass

    print(f"\n{'='*50}")
    print(f"[Scheduler] 开始完整扫描周期 @ {now}")
    print(f"[Scheduler] 账户：${account:,.0f} | 模式：{mode}")

    # ── 动态 watchlist 扩充（合并用户自选 + 热门板块代表股）────
    try:
        from src.trading_agent import build_dynamic_watchlist
        dyn = build_dynamic_watchlist(core=watchlist, max_total=20)
        watchlist = dyn["tickers"]
        print(f"[Scheduler] 动态列表：{dyn['note']}")
    except Exception as e:
        print(f"[Scheduler] 动态列表构建失败，使用原列表：{e}")

    # ── Step 1：新闻预筛 ──────────────────────────────────
    print(f"\n[1/3] 新闻预筛 {len(watchlist)} 只股票...")
    news_result = news_prefilter(watchlist)
    scan_list   = news_result["passed"] + news_result["neutral"]
    blocked     = news_result["blocked"]

    if blocked:
        blocked_names = [b["ticker"] for b in blocked]
        print(f"  ❌ 封锁：{blocked_names}（重大负面新闻）")
        if use_telegram and NINE_GATE_AS_SIGNAL:   # 九关降级后扫描只记录，不再推送
            send_telegram(
                f"⚠️ 新闻过滤\n"
                f"以下股票因负面新闻跳过：{', '.join(blocked_names)}"
            )
    print(f"  ✅ 进入分析：{scan_list}")

    # ── Step 2：技术扫描 ─────────────────────────────────
    print(f"\n[2/3] 技术+基本面扫描 {len(scan_list)} 只...")
    if not scan_list:
        print("  所有股票被新闻过滤，本次跳过")
        return {}

    scan_result = run_scan(
        watchlist  = scan_list,
        account_value = account,
        direction  = "LONG",
        auto_paper = NINE_GATE_AS_SIGNAL,
        mode       = mode,
    )

    if not NINE_GATE_AS_SIGNAL:
        n_go = len(scan_result.get("go_signals", []))
        print(f"\n[3/3] 九关已降级为风控层：本次{n_go}个GO仅记录，不开仓、不推送")
        print(f"\n[Scheduler] 扫描周期完成（仅记录）✓\n{'='*50}")
        return scan_result

    # ── Step 3：推送 GO 信号 ────────────────────────────
    go_signals = scan_result.get("go_signals", [])
    print(f"\n[3/3] 推送通知（{len(go_signals)} 个GO信号）...")
    if use_telegram:
        if go_signals:
            for sig in go_signals:
                msg_sig = (
                    f"🚀 <b>Agent GO信号</b>\n"
                    f"<b>{sig['ticker']}</b> @ ${sig.get('price', 0):.2f}\n"
                    f"冷静评分：{sig.get('score', 0)}\n"
                    f"辩论结论：{sig.get('debate_conclusion', 'N/A')}\n"
                    f"看多力度：{sig.get('bull_conviction', 'N/A')} | "
                    f"风险：{sig.get('bear_severity', 'N/A')}\n"
                    f"Kelly仓位：${sig.get('kelly_usd', 0):.0f}\n"
                )
                entry  = sig.get("entry_price")
                stop   = sig.get("stop_loss")
                target = sig.get("target_1")
                shares = sig.get("shares")
                if entry and stop and target:
                    rr = (target - entry) / (entry - stop) if entry > stop else 0
                    limit_px = round(entry * 1.005, 2)   # 最大追价 0.5%，超过此价跳过本笔
                    msg_sig += (
                        f"—\n"
                        f"入场区间：${entry:.2f}"
                        f"{f'  ×{shares}股' if shares else ''}\n"
                        f"止损：${stop:.2f} | 目标：${target:.2f}\n"
                        f"R:R = 1:{rr:.1f}\n"
                        f"⚡ <b>限价上限：${limit_px:.2f}</b>  超过此价跳过本笔\n"
                    )
                # 附加长持评分（带超时，避免 yfinance 网络挂起阻塞 GO 信号推送）
                try:
                    from src.long_hold import long_hold_eval, format_longhold_inline
                    from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeout
                    with ThreadPoolExecutor(max_workers=1) as ex:
                        future = ex.submit(long_hold_eval, sig["ticker"])
                        lh = future.result(timeout=20)   # 最多等 20 秒
                    lh_line = format_longhold_inline(lh)
                    if lh_line:
                        msg_sig += lh_line + "\n"
                except (FuturesTimeout, Exception):
                    pass
                msg_sig += (
                    f"详情：/api/debate-with-cold?ticker={sig['ticker']}&account={account:.0f}\n"
                    f"—\n"
                    f"✅ 执行后请记录：<code>/logexec {sig['ticker']} &lt;实际成交价&gt;</code>\n"
                    f"❌ 跳过（超限价）请记录：<code>/logskip {sig['ticker']}</code>"
                )
                send_telegram(msg_sig)
        else:
            send_telegram(f"📊 扫描完成，本次无GO信号（已扫{len(scan_list)}只）")

        # ── 高分但被硬门否决：单独一条可见性提示 ──────────────
        # 不影响GO信号判定/自动开仓逻辑，纯粹是把已经算出来但被扫描日志
        # 吞掉的高分记录露出来，供人工判断要不要手动多看一眼。
        # 只用"是否真的被推过GO"（go_tickers）判断，不用verdict=="GO"——
        # 否则cold_decision判GO但被debate否掉（AVOID/WAIT）的票会两边都
        # 看不到：既不进GO推送，也会被verdict过滤条件挡在这条摘要外面。
        go_tickers = {s["ticker"] for s in scan_result.get("go_signals", [])}
        high_score_vetoes = sorted(
            [r for r in scan_result.get("results", [])
             if r.get("ticker") not in go_tickers
             and (r.get("score") or 0) >= HIGH_SCORE_VETO_THRESHOLD],
            key=lambda r: r.get("score", 0), reverse=True,
        )
        if high_score_vetoes:
            # reason 固定格式："以下检查未通过（一票否决）：X, Y"，X/Y是gates字典的key，
            # 逗号分隔。time_window不算真判断（只反映收盘/开盘状态），排除后如果剩下
            # 只有trend一个，说明"就差trend这一票"——用户2026-09-21要求专门标出这种
            # 情况，供自己手动判断要不要顶着中期均线死叉赌一把，系统本身不会自动开仓。
            # 2026-09-22：同一逻辑扩展到"仅volume一票"（当天NVDA/MRVL高分被量能单独
            # 拦下就是这种情况），且用户要求直接在推送文案里写明"可以考虑手动赌一把"，
            # 不只是打个缩写标签。
            PREFIX = "以下检查未通过（一票否决）："
            SOLO_VETO_TAGS = {
                "trend":  "⚡仅trend一票，可以考虑手动赌一把 ",
                "volume": "⚡仅volume一票，可以考虑手动赌一把 ",
            }
            # 大白话版分析模板：把gate自己的note（原始数字/术语）套进一句能直接拿来
            # 做决策的人话解释，而不是原样甩一句技术note出来。note本身仍然附在句尾，
            # 供想看原始数字的人核对，不是替换掉它。
            SOLO_VETO_PLAIN = {
                "trend": lambda note: (
                    "大白话：其他检查都过了，就差这一条——它现在比200日均线还低，"
                    "说明长期趋势还没转头向上。想赌的话赌的是"
                    "'短线反弹能不能盖过长期趋势的逆风'，不是公司出了什么新问题。"
                    f"（原始数据：{note}）" if note else ""
                ),
                "volume": lambda note: (
                    "大白话：其他检查都过了，就差这一条——今天的成交量跟价格走势不太"
                    "匹配（该放量没放量，或者放得不正常）。想赌的话赌的是"
                    "'这波量能只是暂时没跟上，不是资金已经在偷偷撤'。"
                    f"（原始数据：{note}）" if note else ""
                ),
            }
            lines = ["👀 <b>高分但被硬门否决</b>（仅供参考，不构成入场建议）"]
            for r in high_score_vetoes[:5]:
                reason = r.get("reason", "")
                failed = [g.strip() for g in reason.removeprefix(PREFIX).split(",")]
                non_time_failed = [g for g in failed if g != "time_window"]
                sole_gate = non_time_failed[0] if len(non_time_failed) == 1 else None
                tag = SOLO_VETO_TAGS.get(sole_gate, "") if sole_gate else ""
                lines.append(f"• {tag}{r['ticker']} 分{r.get('score')} @ ${r.get('price', 0):.2f} — {reason}")
                if sole_gate:
                    note = r.get("failed_gate_notes", {}).get(sole_gate, "")
                    plain_fn = SOLO_VETO_PLAIN.get(sole_gate)
                    plain = plain_fn(note) if plain_fn else ""
                    if plain:
                        lines.append(f"   {plain}")
                    elif note:
                        lines.append(f"   分析：{note}")
            send_telegram("\n".join(lines))

    print(f"\n[Scheduler] 扫描周期完成 ✓\n{'='*50}")
    return scan_result


def monitor_cycle(mode: str = "paper", use_telegram: bool = True):
    """监控持仓，自动止损，推送警报。"""
    result  = run_monitor(mode, auto_stop=True)
    alerts  = result.get("alerts", [])
    closed  = result.get("auto_closed", [])

    if closed and use_telegram:
        for c in closed:
            notify_stop_loss(c["ticker"], c["pnl"], reason=c.get("reason", "自动止损"))

    if alerts and use_telegram:
        send_telegram(
            f"⚡ 持仓警报\n" + "\n".join(f"• {a}" for a in alerts)
        )
    return result


def report_cycle(mode: str = "paper", use_telegram: bool = True):
    """每日报告 + GEX 快照 + 推送。"""
    report = daily_report(mode)
    if use_telegram:
        notify_daily_report(report)

    # GEX 快照（独立发送，避免日报消息过长）
    if use_telegram:
        try:
            from src.gex_scanner import gex_daily_snapshot, format_gex_telegram
            results = gex_daily_snapshot()
            send_telegram(format_gex_telegram(results))
            print("[GEX] 收盘快照已推送")
        except Exception as e:
            print(f"[GEX] 快照推送失败：{e}")

    return report


# ─────────────────────────────────────────────────────────────
# 调度器主循环（轻量级，无需 APScheduler）
# ─────────────────────────────────────────────────────────────

CATCHUP_MINUTES = 15   # 任务计划时间后这么多分钟内仍可补跑（超过就当天放弃，避免重启时补跑早盘任务）


# "今天已执行"的任务记录写进文件：只放内存的话，重启后新进程会把CATCHUP_MINUTES窗口内
# 刚跑过的任务再跑一次（2026-09-29 15:11重启时15:00的盘中检查就被补跑了一次；晨报/周报
# 会因此重复推送）。
_EXECUTED_FILE = os.path.join(os.path.dirname(__file__), "..", "data", "scheduler_executed.json")


def load_executed(date_str: str, path: str = _EXECUTED_FILE) -> set:
    """读回date_str当天已执行的任务key；文件不存在、损坏或不是今天的，返回空集合。"""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return set(data.get("keys", [])) if data.get("date") == date_str else set()
    except (OSError, ValueError):
        return set()


def save_executed(date_str: str, keys: set, path: str = _EXECUTED_FILE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump({"date": date_str, "keys": sorted(k for k in keys if k.startswith(date_str))}, f, ensure_ascii=False)
    os.replace(tmp, path)


def is_due(now: datetime, h: int, m: int, catchup: int = CATCHUP_MINUTES) -> bool:
    """now是否落在计划时间(h:m)起catchup分钟的窗口内（纯函数）。"""
    minutes = now.hour * 60 + now.minute
    start = h * 60 + m
    return start <= minutes < start + catchup


def is_market_day() -> bool:
    """简单判断：周一至周五（不含节假日，节假日影响较小可接受）。"""
    return datetime.now(ET).weekday() < 5


def run_scheduler(watchlist: list, account: float, mode: str = "paper",
                  use_telegram: bool = True):
    """
    主调度循环。每分钟检查是否到了预定时间。

    美东时间计划见下方SCHEDULE。
    """
    def _latest_watchlist():
        """每次扫描前重新读取 watchlist.txt，支持 Telegram 实时更新。"""
        return load_watchlist(",".join(watchlist))

    def _macro_refresh():
        """每日 09:00 晨报：宏观快照 + 板块轮动 + 动态 watchlist 预告。
        任务1（宏观）/ 任务2（板块）/ 任务4（13D/G）并行下载，
        任务3（动态watchlist）等待任务2板块缓存就绪后串行执行。
        """
        from concurrent.futures import ThreadPoolExecutor, as_completed

        macro_msgs  = []   # 收集各任务的 Telegram 消息，按顺序统一发送
        sector_ok   = False

        def _task_macro():
            try:
                from src.macro_filter import full_macro_report, format_macro_telegram
                report = full_macro_report(_latest_watchlist())
                print(f"[Macro] 宏观快照已刷新：{report.get('master_action', '')}")
                return ("macro", format_macro_telegram(report))
            except Exception as e:
                print(f"[Macro] 宏观刷新失败：{e}")
                return ("macro", None)

        def _task_sector():
            try:
                from src.sector_rotation import fetch_sector_rankings, format_telegram_report
                fetch_sector_rankings(force=True)
                print("[Sector] 板块轮动已刷新")
                return ("sector", format_telegram_report())
            except Exception as e:
                print(f"[Sector] 板块轮动刷新失败：{e}")
                return ("sector", None)

        def _task_13dg():
            try:
                from src.sec_13dg_monitor import run_13dg_monitor
                wl  = _latest_watchlist()
                r13 = run_13dg_monitor(watchlist=wl,
                                       send_fn=send_telegram if use_telegram else None)
                if r13["new_count"]:
                    print(f"[13D/G] 推送 {r13['new_count']} 条新申报：{r13['pushed']}")
                else:
                    print("[13D/G] 无新机构大仓申报")
                return ("13dg", None)   # 13D/G 内部已自行推送
            except Exception as e:
                print(f"[13D/G] 监控失败：{e}")
                return ("13dg", None)

        def _task_debt_event():
            try:
                from src.debt_event_monitor import run_debt_event_monitor
                wl  = _latest_watchlist()
                rde = run_debt_event_monitor(watchlist=wl,
                                             send_fn=send_telegram if use_telegram else None)
                if rde["new_count"]:
                    print(f"[发债事件] 推送 {rde['new_count']} 条新公告：{rde['pushed']}")
                else:
                    print("[发债事件] 无新发债/可转债公告")
                return ("debt_event", None)   # 内部已自行推送
            except Exception as e:
                print(f"[发债事件] 监控失败：{e}")
                return ("debt_event", None)

        def _task_breadth():
            """宏观广度快照（收益率曲线+跨资产risk-on/off），2026-07-21新增。
            供 cold_model.py 的 macro_breadth gate 全天读取，不单独推送Telegram
            （信息量不大，跟macro_refresh的宏观快照一起看即可，避免刷屏）。"""
            try:
                from src.market_breadth import save_breadth_snapshot
                snap = save_breadth_snapshot()
                print(f"[Breadth] 宏观广度快照已刷新：{snap.get('rs_mode')}/{snap.get('yc_signal')}")
                return ("breadth", None)
            except Exception as e:
                print(f"[Breadth] 宏观广度刷新失败：{e}")
                return ("breadth", None)

        def _task_news_event():
            """新闻事件快照（Yahoo个股RSS硬性负面关键词），2026-07-21新增。
            供 cold_model.py 的 news_event gate 全天读取。命中时才推送Telegram
            （正常情况——即大多数时候——不发消息，避免刷屏）。"""
            try:
                from src.news_aggregator import run_news_event_monitor
                wl  = _latest_watchlist()
                rne = run_news_event_monitor(wl)
                if rne["hard_blocked"]:
                    print(f"[NewsEvent] 命中{len(rne['hard_blocked'])}只：{rne['hard_blocked']}")
                    if use_telegram:
                        send_telegram(
                            f"📰 <b>新闻警示</b>\n命中硬性负面关键词：{', '.join(rne['hard_blocked'])}\n"
                            f"（关键词匹配非100%精确，建议人工核实后再决定是否规避）"
                        )
                else:
                    print(f"[NewsEvent] 快照已刷新（{rne['checked']}只），无命中")
                return ("news_event", None)
            except Exception as e:
                print(f"[NewsEvent] 刷新失败：{e}")
                return ("news_event", None)

        def _task_rate_expectation():
            """美联储加息/降息隐含概率快照（Fed Funds期货推算），2026-09-16新增。
            全局宏观信号（不分ticker），供 cold_model.py 的 fed_rate_expectation
            gate 全天读取，不单独推送Telegram（跟breadth同类，信息量不大，
            需要时用 /fedwatch 按需查）。"""
            try:
                from src.rate_expectations import save_rate_expectation_snapshot
                snap = save_rate_expectation_snapshot()
                print(f"[FedRate] 加息概率快照已刷新：{snap.get('note', '')}")
                return ("rate_expectation", None)
            except Exception as e:
                print(f"[FedRate] 加息概率刷新失败：{e}")
                return ("rate_expectation", None)

        # ── 任务1 / 2 / 4 / 5 / 6 / 7 并行执行 ────────────────
        results = {}
        with ThreadPoolExecutor(max_workers=7) as ex:
            futures = {
                ex.submit(_task_macro):             "macro",
                ex.submit(_task_sector):             "sector",
                ex.submit(_task_13dg):               "13dg",
                ex.submit(_task_debt_event):          "debt_event",
                ex.submit(_task_breadth):             "breadth",
                ex.submit(_task_news_event):          "news_event",
                ex.submit(_task_rate_expectation):    "rate_expectation",
            }
            for fut in as_completed(futures):
                kind, msg = fut.result()
                results[kind] = msg

        # ── 按顺序发送 Telegram 消息（宏观→板块）──────────────
        if use_telegram:
            for key in ("macro", "sector"):
                if results.get(key):
                    send_telegram(results[key])

        # ── 任务3：动态 watchlist（依赖任务2的板块缓存）────────
        try:
            from src.trading_agent import build_dynamic_watchlist
            core_wl = _latest_watchlist()
            dyn = build_dynamic_watchlist(core=core_wl, max_total=20)
            if use_telegram and dyn.get("sector_add"):
                sector_info = "\n".join(
                    f"  [{s['rank']}] {s['name']}（{s['etf']}）热度{s['heat']:+.1f}%"
                    + ("↑" if s["accel"] else "")
                    for s in dyn.get("sectors_used", [])
                )
                sector_add_display = dyn['sector_add']
                add_suffix = f"（共{len(sector_add_display)}只）" if len(sector_add_display) > 10 else ""
                send_telegram(
                    f"📋 <b>今日扫描列表（{dyn['total']}只）</b>\n\n"
                    f"核心持续：{', '.join(dyn['core'][:8]) or '无'}\n"
                    f"板块追加{add_suffix}：{', '.join(sector_add_display[:10])}\n\n"
                    f"🎯 当前热门板块：\n{sector_info}"
                )
            print(f"[Sector] 动态 watchlist：{dyn['total']} 只（{dyn.get('note','')}）")

            # ── 空头成交量快照（FINRA官方T+1数据），2026-08-13新增 ──
            # 依赖动态watchlist（含板块轮动临时追加股），覆盖范围比固定
            # watchlist.txt更全，避免盘中扫描到的临时股票查不到基线。
            # 供 cold_model.py 的 short_volume gate（仅展示不否决）全天读取，
            # 不单独推送Telegram（信号本身还在观察期，不主动打扰，需要时用
            # /shortvol 或 /check 按需查）。
            try:
                from src.short_volume_monitor import run_short_volume_monitor
                rsv = run_short_volume_monitor(dyn.get("tickers") or core_wl)
                if rsv.get("ok"):
                    print(f"[ShortVolume] 快照已刷新：{rsv.get('tickers')}")
                else:
                    print(f"[ShortVolume] 刷新失败：{rsv.get('note')}")
            except Exception as e:
                print(f"[ShortVolume] 刷新失败：{e}")
        except Exception as e:
            print(f"[Sector] 动态 watchlist 构建失败：{e}")
            # 动态watchlist失败时退化用固定watchlist，仍尝试刷新空头成交量
            try:
                from src.short_volume_monitor import run_short_volume_monitor
                run_short_volume_monitor(_latest_watchlist())
            except Exception as e2:
                print(f"[ShortVolume] 刷新失败（降级路径）：{e2}")

    def _afternoon_13dg():
        """14:00 午后再查一次13D/G + 发债事件（大陆时间07:00前提交的申报可能当天才出现）。"""
        try:
            from src.sec_13dg_monitor import run_13dg_monitor
            wl = _latest_watchlist()
            r13 = run_13dg_monitor(watchlist=wl,
                                   send_fn=send_telegram if use_telegram else None)
            if r13["new_count"]:
                print(f"[13D/G] 午后推送 {r13['new_count']} 条新申报")
        except Exception as e:
            print(f"[13D/G] 午后监控失败：{e}")

        try:
            from src.debt_event_monitor import run_debt_event_monitor
            wl = _latest_watchlist()
            rde = run_debt_event_monitor(watchlist=wl,
                                         send_fn=send_telegram if use_telegram else None)
            if rde["new_count"]:
                print(f"[发债事件] 午后推送 {rde['new_count']} 条新公告")
        except Exception as e:
            print(f"[发债事件] 午后监控失败：{e}")

        try:
            from src.news_aggregator import run_news_event_monitor
            wl = _latest_watchlist()
            rne = run_news_event_monitor(wl)
            if rne["hard_blocked"] and use_telegram:
                send_telegram(
                    f"📰 <b>新闻警示（午后刷新）</b>\n命中硬性负面关键词：{', '.join(rne['hard_blocked'])}\n"
                    f"（关键词匹配非100%精确，建议人工核实后再决定是否规避）"
                )
            print(f"[NewsEvent] 午后快照已刷新（{rne['checked']}只）")
        except Exception as e:
            print(f"[NewsEvent] 午后刷新失败：{e}")

    def _intraday_check():
        """
        盘中加密检查（10:00/11:00/12:00/13:00/14:05/15:00）：
        1. 刷新宏观快照——避免 macro_gate_check() 因快照超过2小时陈旧而静默跳过宏观否决保护
        2. 刷新宏观广度快照——同理，避免 breadth_gate_check() 因快照过期而失去参考意义
        3. 监控持仓止损/目标——原设计一天只在12:00检查一次，
           若价格在两次检查之间跌破止损位后持续下探，只能按下次检查时的市价平仓，
           实际亏损可能明显超过设计的止损距离（2026-07 复盘 MRNA/BIIB 均出现此问题）
        4. UOA监控列表扫描（2026-07-21新增）——用户通过/uoa TICKER注册的股票，
           只推送"今天首次出现"或"严重程度升级"的异常大单，避免同一个大单
           每小时重复刷屏
        """
        try:
            from src.macro_filter import full_macro_report
            full_macro_report(_latest_watchlist())
        except Exception as e:
            print(f"[Macro] 盘中快照刷新失败：{e}")
        try:
            from src.market_breadth import save_breadth_snapshot
            save_breadth_snapshot()
        except Exception as e:
            print(f"[Breadth] 盘中快照刷新失败：{e}")
        try:
            from src.smart_money import check_uoa_watchlist_for_new_alerts, format_large_orders_telegram
            uoa_results = check_uoa_watchlist_for_new_alerts()
            for tk, data in uoa_results.items():
                msg = format_large_orders_telegram({
                    "ok": True, "ticker": tk,
                    "price": data["price"], "quote_time": data["quote_time"],
                    "alerts": data["alerts"],
                })
                print(f"[UOA] {tk} 发现{len(data['alerts'])}条新异常大单")
                if use_telegram:
                    send_telegram(msg)
        except Exception as e:
            print(f"[UOA] 监控扫描失败：{e}")
        monitor_cycle(mode, use_telegram)
        # 月度动量账本单独盯止损（-20%保护性止损，无时间止损）
        try:
            from src.paper_trading import list_positions
            if list_positions("momentum").get("open"):
                monitor_cycle("momentum", use_telegram)
        except Exception as e:
            print(f"[Momentum] 止损监控失败：{e}")

    def _failed_breakout_log():
        """16:20 假突破前向样本记录（观察期，只记录不推送）：形态+伽马结构+8-K/新闻标签，
        并回填之前样本的1/3/5日后涨跌。放在收盘20分钟后，等日线收盘价定稿。"""
        try:
            from src.failed_breakout_log import run_failed_breakout_log
            r = run_failed_breakout_log(_latest_watchlist())
            print(f"[FailedBreakout] 新增{len(r['new'])}笔{r['new']}，回填{r['filled']}项，累计{r['total']}笔"
                  + (f"，{len(r['errors'])}只取数失败" if r["errors"] else ""))
        except Exception as e:
            print(f"[FailedBreakout] 记录失败：{e}")

    def _weekly_performance():
        """周五16:30 模拟盘周报（quantstats资金曲线指标）。子进程运行，避免约160MB常驻内存。"""
        if datetime.now(ET).weekday() != 4:
            return
        try:
            from src.performance_report import run_in_subprocess
            msg = run_in_subprocess()
            print("[Perf] 周报已生成")
            if use_telegram:
                send_telegram(msg)
        except Exception as e:
            print(f"[Perf] 周报生成失败：{e}")

    def _event_lab():
        """15:50 事件实验室（只记录不下单）：刷新财报日历、登记确认的财报、按入场/退出/
        财报后三个阶段采集独立的指示性报价，不拼接旧期权快照。
        子进程运行：刷新日历时内存会涨约160MB，不能留在常驻进程里。"""
        try:
            from src.event_lab import run_in_subprocess
            print(f"[EventLab] {run_in_subprocess(_latest_watchlist())}")
        except Exception as e:
            print(f"[EventLab] 运行失败：{e}")

    def _options_watch():
        """16:10 期权纸上交易盯盘：收盘后按事先写死的规则检查失效/时间止损/到期，触发就记平仓并推送。"""
        try:
            from src.options_watch import run_options_watch, status_line
            for msg in run_options_watch():
                if use_telegram:
                    send_telegram(msg)
            print(f"[OptionsWatch] {status_line()}")
        except Exception as e:
            print(f"[OptionsWatch] 运行失败：{e}")
        # Reuse this window; never enter the trading, repricing or mirror paths.
        if mode != "paper":
            return
        try:
            from src.options_auto import _FILE
            from src.options_expiry import reconcile
            synced, unresolved = reconcile(_FILE, mode=mode, dry_run=False)
            if synced or unresolved:
                print(f"[OptionsExpiry] 过期未成交 {synced}，保留待核 {unresolved}")
        except Exception as e:
            print(f"[OptionsExpiry] 未能完成终态核对，保留原记录：{type(e).__name__}")

    def _options_auto(allow_open: bool):
        """SPY卖put价差（Alpaca模拟账户，规则见src/options_auto.py）：10:30平仓检查+开仓，
        15:30只做平仓检查。子进程运行，alpaca-py不常驻内存。"""
        try:
            from src.options_auto import run_in_subprocess
            r = run_in_subprocess(allow_open=allow_open)
            for msg in r["msgs"]:
                if use_telegram:
                    send_telegram(msg)
            print(f"[OptionsAuto] {r['status']}" + (f"；{len(r['msgs'])}条推送" if r["msgs"] else ""))
        except Exception as e:
            print(f"[OptionsAuto] 运行失败：{e}")
            if use_telegram:
                send_telegram(f"❌ SPY卖put价差检查失败：{str(e)[:200]}")

    def _options_guard():
        """期权盘中检查：开仓单改价（2026-10-01）+ 持仓止损/时间平仓、补挂止盈单（2026-10-07）。
        今天有未成交开仓单或有持仓才起子进程。"""
        try:
            from src.options_auto import needs_guard, run_in_subprocess
            if not needs_guard():
                return
            r = run_in_subprocess(guard_only=True)
            for msg in r["msgs"]:
                if use_telegram:
                    send_telegram(msg)
            print(f"[OptionsGuard] {r['status']}")
        except Exception as e:
            print(f"[OptionsGuard] 运行失败：{e}")

    def _overnight_lab():
        """15:45 H4隔夜放量前向登记（只记录不下单）：先给昨天的记录填今天开盘价，再记今天的信号和对照。"""
        try:
            from src.overnight_lab import run_in_subprocess   # 约530只，子进程跑（PR#52）
            print(f"[Overnight] {run_in_subprocess(_latest_watchlist())}")
        except Exception as e:
            print(f"[Overnight] 运行失败：{e}")

    def _momentum_rebalance():
        """15:40 月度动量换仓（只在每月最后一个交易日执行，其他日子直接跳过）。"""
        try:
            from src.momentum_book import rebalance, format_rebalance
            r = rebalance(_latest_watchlist())
            msg = format_rebalance(r)
            if msg:
                print(f"[Momentum] {r.get('actions')}")
                if use_telegram:
                    send_telegram(msg)
        except Exception as e:
            print(f"[Momentum] 换仓失败：{e}")
            if use_telegram:
                send_telegram(f"❌ 月度动量换仓失败：{str(e)[:200]}")
        # 行业ETF动量账本（对照组，2026-10-30起）：跟在动量账本后面，失败互不影响
        try:
            from src.etf_momentum_book import rebalance as etf_rebalance, format_rebalance as etf_format
            r = etf_rebalance()
            msg = etf_format(r)
            if msg:
                print(f"[EtfMomentum] 持仓{r.get('targets')} 成本${r.get('cost')}")
                if use_telegram:
                    send_telegram(msg)
        except Exception as e:
            print(f"[EtfMomentum] 换仓失败：{e}")
            if use_telegram:
                send_telegram(f"❌ 行业ETF动量账本换仓失败：{str(e)[:200]}")

    SCHEDULE = {
        (9,   0): ("macro_refresh",   _macro_refresh),
        (10,  0): ("intraday_check_1", _intraday_check),
        (10, 30): ("options_auto",    lambda: _options_auto(True)),
        (11,  0): ("intraday_check_2", _intraday_check),
        (12,  0): ("intraday_check_3", _intraday_check),
        (13,  0): ("intraday_check_4", _intraday_check),
        (14,  0): ("afternoon_13dg",  _afternoon_13dg),
        (14,  5): ("intraday_check_5", _intraday_check),
        (15,  0): ("intraday_check_6", _intraday_check),
        (15, 30): ("options_auto_exit", lambda: _options_auto(False)),
        (15, 40): ("momentum_rebalance", _momentum_rebalance),
        (15, 45): ("overnight_lab",   _overnight_lab),
        (15, 50): ("event_lab",       _event_lab),
        (16,  5): ("daily_report",   lambda: report_cycle(mode, use_telegram)),
        (16, 10): ("options_watch",   _options_watch),
        (16, 20): ("failed_breakout_log", _failed_breakout_log),
        (16, 30): ("weekly_performance", _weekly_performance),
    }
    # 期权盘中检查（改价+止损+补挂止盈单）：约每30分钟一次，错开整点的盘中检查（同一分钟只能放一个任务）。
    # 9:45那次是为了早点挂上止盈单（开盘头几分钟报价太宽，不放在9:30-9:35）
    for h, m in ((9, 45), (11, 5), (11, 35), (12, 5), (12, 35), (13, 5), (13, 35), (14, 10), (14, 35), (15, 5)):
        SCHEDULE[(h, m)] = (f"options_guard_{h:02d}{m:02d}", _options_guard)

    executed_today = load_executed(datetime.now(ET).strftime("%Y-%m-%d"))
    if executed_today:
        print(f"[Scheduler] 读回今天已执行的任务{len(executed_today)}个，重启后不会重复执行")

    try:
        from src.paper_trading import list_positions
        live_value = list_positions(mode).get("account", {}).get("current_value")
        if live_value:
            account = live_value
    except Exception:
        pass

    # A maintenance restart may suppress just this banner. Keep the bot,
    # scheduled notifications and error messages enabled as usual.
    if use_telegram and os.getenv("STOCK_SCHEDULER_SILENT_START") != "1":
        send_telegram(
            f"🤖 <b>TradingAgent 启动</b>\n"
            f"账户：${account:,.0f} | 模式：{mode}\n"
            f"监控股票：{', '.join(watchlist[:8])}{'...' if len(watchlist)>8 else ''}\n"
            f"计划（ET）：09:00晨报 / 10:00-15:00每小时监控 / 10:30+15:30 SPY卖put价差（未成交每30分钟改价）/ "
            f"15:40月度动量（月末）/ 15:45隔夜放量登记 / 15:50事件实验室 / 16:05日报 / "
            f"16:10期权盯盘 / 16:20假突破记录 / 周五16:30周报"
        )

    print(f"[Scheduler] Agent 启动，按 Ctrl+C 停止")
    print(f"[Scheduler] Telegram：{'已配置' if TELEGRAM_BOT_TOKEN else '未配置（建议配置）'}")
    print(f"[Scheduler] 监控 {len(watchlist)} 只股票 @ ${account:,.0f}")

    while True:
        try:
            now  = datetime.now(ET)
            hhmm = (now.hour, now.minute)
            date_str = now.strftime("%Y-%m-%d")

            if is_market_day():
                # 2026-09-29：原来要求分钟完全对上（hhmm == (h, m)），前一个任务跑过了
                # 下一个任务的那一分钟，下一个就会被整次跳过（15:30扫描/15:40动量/
                # 15:50事件实验室挤在20分钟里）。改为按时间顺序、计划时间后
                # CATCHUP_MINUTES内都可补跑，每个任务执行前重新取当前时间。
                for (h, m), (label, func) in sorted(SCHEDULE.items()):
                    key = f"{date_str}_{label}"
                    now = datetime.now(ET)
                    if key in executed_today or not is_due(now, h, m):
                        continue
                    executed_today.add(key)
                    try:
                        save_executed(date_str, executed_today)
                    except OSError as e:
                        print(f"[Scheduler] 已执行记录写入失败（不影响运行）：{e}")
                    late = (now.hour, now.minute) != (h, m)
                    print(f"\n[Scheduler] 执行：{label} @ {now.strftime('%H:%M ET')}"
                          + (f"（计划{h:02d}:{m:02d}，补跑）" if late else ""))
                    try:
                        func()
                    except Exception as e:
                        print(f"[Scheduler] {label} 执行出错：{e}")
                        if use_telegram:
                            send_telegram(f"❌ Agent错误：{label}\n{str(e)[:200]}")

            # 每天午夜清空已执行记录
            if hhmm == (0, 1):
                executed_today.clear()

            time.sleep(30)  # 每30秒检查一次（减少任务触发延迟）

        except KeyboardInterrupt:
            print("\n[Scheduler] 已停止")
            if use_telegram:
                send_telegram("⛔ TradingAgent 已停止")
            break
        except Exception as e:
            print(f"[Scheduler] 主循环异常：{e}")
            time.sleep(60)


# ─────────────────────────────────────────────────────────────
# 部署信息（运行时打印）
# ─────────────────────────────────────────────────────────────

def print_deployment_guide():
    guide = """
╔══════════════════════════════════════════════════════════════╗
║              部署到云服务器（全天候自动运行）                      ║
╠══════════════════════════════════════════════════════════════╣
║                                                              ║
║  推荐方案：DigitalOcean Droplet（$6/月，1GB内存）               ║
║  或：AWS EC2 t2.micro（免费1年）                               ║
║  或：Render.com（免费tier，每月750小时）                         ║
║                                                              ║
║  1. 服务器上安装依赖：                                          ║
║     pip install -r requirements.txt                           ║
║                                                              ║
║  2. 设置环境变量（Telegram通知）：                               ║
║     export TELEGRAM_BOT_TOKEN="你的token"                     ║
║     export TELEGRAM_CHAT_ID="你的chat_id"                     ║
║                                                              ║
║  3. 后台运行（nohup）：                                         ║
║     nohup python scheduler.py --telegram &                    ║
║     tail -f nohup.out  # 查看日志                             ║
║                                                              ║
║  4. 或用 systemd 服务（开机自启）：                              ║
║     见 deploy/trading-agent.service                           ║
║                                                              ║
║  每月成本估算：                                                 ║
║    服务器：$0-8                                                ║
║    数据：$0（yfinance免费）                                    ║
║    通知：$0（Telegram免费）                                    ║
║    LLM：$0（当前系统无LLM调用）                                 ║
║    ─────────────────────────                                  ║
║    总计：$0-8/月                                               ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"""
    print(guide)


# ─────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────

def load_watchlist(watchlist_arg: str) -> list:
    """
    读取自选股列表。优先级：
      1. watchlist.txt 文件（每行一个代码）
      2. --watchlist 命令行参数
      3. 内置默认列表
    """
    wl_file = os.path.join(os.path.dirname(__file__), "..", "watchlist.txt")
    if os.path.exists(wl_file):
        with open(wl_file, "r", encoding="utf-8") as f:
            tickers = [
                line.strip().upper()
                for line in f
                if line.strip() and not line.strip().startswith("#")
            ]
        if tickers:
            print(f"[Scheduler] 从 watchlist.txt 加载 {len(tickers)} 只股票")
            return tickers
    return [t.strip().upper() for t in watchlist_arg.split(",") if t.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TradingAgent Scheduler")
    parser.add_argument("--watchlist", default=",".join(DEFAULT_WATCHLIST))
    parser.add_argument("--account",   type=float, default=2000)
    parser.add_argument("--mode",      default="paper", choices=["paper", "real"])
    parser.add_argument("--telegram",  action="store_true", help="开启 Telegram 通知")
    parser.add_argument("--test",      action="store_true", help="立即运行一次扫描（测试用）")
    parser.add_argument("--deploy",    action="store_true", help="打印部署指南")
    args = parser.parse_args()

    tickers = load_watchlist(args.watchlist)

    # 启动 Telegram 指令监听
    if args.telegram:
        from src.telegram_bot import start_bot_thread
        start_bot_thread()

    if args.deploy:
        print_deployment_guide()
    elif args.test:
        print("[Test] 立即执行一次完整扫描...")
        result = full_scan_cycle(tickers, args.account, args.mode, args.telegram)
        print(json.dumps(result, ensure_ascii=False, indent=2, default=str))
    else:
        run_scheduler(tickers, args.account, args.mode, args.telegram)
