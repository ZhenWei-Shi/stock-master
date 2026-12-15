# 卖 put 价差的前向影子对照

本地两本独立美元账各从 2,000 美元现金开始，现金不计息，每组最多同时持有一笔价差。扫描组在九只 ETF 里选合格且 IV/RV 最高者，并列时沿用原股池顺序。固定组只检查 TLT，仍需 IV/RV ≥ 1。两组共同使用原有的到期、delta、宽度、权利金、流动性、10% 单笔风险、VIX、止盈、连续两次止损和时间退出规则。

交易日美东 10:30 先查退出，再看入场。其他原盘中风控时点只看退出。净信用按卖腿 bid 减买腿 ask，退出借方按短腿 ask 减长腿 bid，止盈按原限价入账。两腿报价必须在决策前 90 秒内、报价有效，成交张数受可见数量和费用后预算约束；平仓盘口数量不足则继续持有并报告。模型费为每张每腿每次 0.07 美元，一组一张往返 0.28 美元。这个预先登记的近似值用于两组。实际券商挂单排队、部分成交和提前指派须另看 paper 回执。持仓过期且缺少有效退出时锁住该组，标记待核。

价格与历史波动率取当时可见的 Yahoo 日线，期权取 Alpaca 的 `indicative` 只读行情。九只共享快照完整才评价选股；缺关键数据时两组暂停新开，已有仓位仍独立核退出。高 VIX 或完整筛选后均不合格时可持现金。平台提供的指示性报价经过调整。[Alpaca 期权行情说明](https://docs.alpaca.markets/us/reference/optionchain)

初始化、状态、观察分别使用以下入口。数据库仅首次创建。SQLite 同一事务写入双账、原始输入和日内回执，以日期和窗口去重。调度迟到超过五分钟跳过，历史信号无法回填。

```powershell
python -m src.put_pair_run init --db PATH --start YYYY-MM-DD
python -m src.put_pair_run status --db PATH --as-of YYYY-MM-DD
.\research\run_put_pair.ps1 -Action probe -Python PYTHON -Database PATH -CredentialPath EXISTING_DPAPI
.\research\install_put_pair_task.ps1 -Python PYTHON -Database PATH -CredentialPath EXISTING_DPAPI
```

报告先核日期、10:30 回执和末次观察时间。当天缺回执时标出缺口。金额字段以美分表示，开仓按两腿即时平仓报价估值。有未平仓且缺当期估值时净值差为空。排名集中度使用共同的 2,000 美元参考预算，实际各组开仓使用本组可用资金。报告分别列出可评价日、零候选日、缺数日、第一名与唯一合格者次数、按标的的开平次数和已实现费后盈亏。同标的同一交易的相同收益，不能证明扫描方法增加收益。

Windows 任务要求本机使用美东时区且登记用户已登录。需要暂停研究时禁用 `Wiki-PutSpread-Paired-Shadow-v1`，保留原数据库。日终读取状态无需行情凭据。
