class ConfigManager:
    def __init__(self):
        self._patterns = {
            "win_txt_base": {
                "pattern": r"^(?P<Level>[^\t]+)\t(?P<Timestamp>[^\t]+)\t(?P<Source>[^\t]+)\t(?P<EventID>\d+)\t(?P<Task>[^\t]+)\t(?P<Message>.*)$",
                "target_column": "Logs"
            },
            "win_csv_base": {
                "pattern": r"(?P<Message>.*)", 
                "target_column": "Message"
            }
        }

    def get_parser_config(self, format_type: str):
        if format_type == "csv":
            return self._patterns["win_csv_base"]
        return self._patterns["win_txt_base"]