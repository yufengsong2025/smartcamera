import json
import os

class ConfigManager:
    _instance = None
    _config = {}

    def __new__(cls, *args, **kwargs):
        if not cls._instance:
            cls._instance = super(ConfigManager, cls).__new__(cls, *args, **kwargs)
        return cls._instance

    @classmethod
    def load_config(cls, filepath="config.json"):
        if os.path.exists(filepath):
            try:
                with open(filepath, "r", encoding="utf-8") as f:
                    cls._config = json.load(f)
            except Exception as e:
                print(f"[Config] 读取配置文件失败，使用默认参数。原因: {e}")
                cls._config = {}
        else:
            print("[Config] 未找到 config.json，将使用默认内置参数运行。")
            cls._config = {}
        return cls._config

    @classmethod
    def get(cls, section, key, default=None):
        return cls._config.get(section, {}).get(key, default)
