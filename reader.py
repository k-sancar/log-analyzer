from abc import ABC, abstractmethod
from typing import Generator
import pandas as pd
from pathlib import Path
import re 

class BaseLogReader(ABC):

    extension = None

    def __init__(self, file_path: str):
        self.file_path = file_path

    @abstractmethod
    def read_logs(self, chunk_size: int = 10000) -> Generator[pd.DataFrame, None, None]:
        pass

    def validate_path(self) -> bool:
        return Path(self.file_path).is_file()


class CSVLogReader(BaseLogReader):
    extension = ".csv"
    
    def read_logs(self, chunk_size=10000) -> Generator[pd.DataFrame, None, None]:
        if not self.validate_path():
            raise FileNotFoundError(f"File not found: {self.file_path}")
            
        with open(self.file_path, 'r', encoding='utf-8') as f:
            first_line = f.readline()
            
        is_splunk = "_raw" in first_line
        
        if is_splunk:
            reader = pd.read_csv(
                self.file_path, 
                chunksize=chunk_size, 
                index_col=False, 
                low_memory=False,
                on_bad_lines='skip'
            )
        else:
            forced_names = ['Level', 'Timestamp', 'Source', 'EventID', 'Task', 'Message']
            reader = pd.read_csv(
                self.file_path, 
                names=forced_names, 
                header=0, 
                chunksize=chunk_size, 
                index_col=False, 
                low_memory=False,
                on_bad_lines='skip'
            )
            
        yield from reader


class TXTLogReader(BaseLogReader):

    extension = ".txt"
    
    def __init__(self, file_path: str):
        super().__init__(file_path)
        self.header_pattern = re.compile(
                r'^(?:Informacje|Information|Ostrzeżenie|Warning|Błąd|Error|'
                r'Szczegółowe|Verbose|Krytyczny|Critical|Sukcesy inspekcji|'
                r'Audit Success|Niepowodzenia inspekcji|Audit Failure)\t'
            )
    
    def read_logs(self, chunk_size=10000) -> Generator[pd.DataFrame, None, None]:
        if not self.validate_path():
            raise FileNotFoundError(f"File not found: {self.file_path}")

        current_chunk_logs = []
        current_log_lines = []

        with open(self.file_path, 'r', encoding='utf-8') as f:
            for line in f:
                if self.header_pattern.match(line):
                    if current_log_lines:
                        current_chunk_logs.append(' '.join(current_log_lines))
                        current_log_lines = []
                        
                        if len(current_chunk_logs) >= chunk_size:
                            yield pd.DataFrame(current_chunk_logs, columns=['Logs'])
                            current_chunk_logs = []
                
                current_log_lines.append(line.strip())

            if current_log_lines:
                current_chunk_logs.append(' '.join(current_log_lines))
            
            if current_chunk_logs:
                yield pd.DataFrame(current_chunk_logs, columns=['Logs'])

def get_reader(file_path: str) -> BaseLogReader:
    ext = Path(file_path).suffix.lower()

    readers = {cls.extension: cls for cls in BaseLogReader.__subclasses__() if cls.extension}

    reader_cls = readers.get(ext)

    if not reader_cls:
        reader_cls = TXTLogReader 
        
    return reader_cls(file_path)