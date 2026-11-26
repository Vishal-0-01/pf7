import os, sys
os.environ["PORTFOLIO_SKIP_INIT"] = "1"
os.environ["DISABLE_CACHE"] = "1"
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
