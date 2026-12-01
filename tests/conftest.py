import os
import sys
from types import SimpleNamespace

import pytest

# 将项目根目录加入 Python 路径，使 import src.xxx 可用
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@pytest.fixture
def open_session():
    session = SimpleNamespace(active=True, reason="交易时段已结束", late_start=None)
    session.permits_spread = lambda trade, quotes: session.active
    return session
