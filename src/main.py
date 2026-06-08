"""NovelGenerator main entry point"""
import sys
import os
import logging

# Add project root to Python path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 配置全局日志
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)


def main():
    from src.ui.app import NovelGeneratorApp
    app = NovelGeneratorApp()
    app.mainloop()


if __name__ == "__main__":
    main()
