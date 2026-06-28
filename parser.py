from abc import ABC, abstractmethod
import pandas as pd
import numpy as np

class BaseParser(ABC):
    @abstractmethod
    def parse(self, df: pd.DataFrame) -> pd.DataFrame:
        pass

class RegexParser(BaseParser):
    def __init__(self, pattern: str, target_column: str):
        self.pattern = pattern
        self.target_column = target_column
        self.column_map = {
            'Słowa kluczowe': 'Level', 'Keywords': 'Level',
            'Data i godzina': 'Timestamp', 'Date and Time': 'Timestamp', '_time': 'Timestamp',
            'Źródło': 'Source',
            'Identyfikator zdarzenia': 'EventID', 'Event ID': 'EventID',
            '_raw': 'Message'
        }

    def parse(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.rename(columns=self.column_map)

        if 'Logs' in df.columns:
            extracted = df['Logs'].str.extract(self.pattern)
            if not extracted.dropna(how='all').empty:
                df = extracted 

        if 'Message' in df.columns and ('EventID' not in df.columns or df['EventID'].isna().all()):
            df['EventID'] = df['Message'].str.extract(r'EventCode=(\d+)')
            
            df['Source'] = df['Message'].str.extract(r'ComputerName=([^ \r\n\t]+)')
            df['Source'] = df['Source'].fillna(df['Message'].str.extract(r'SourceName=([^ \r\n\t]+)')[0])

            df['Level'] = df['Message'].str.extract(r'\bType=([^ \r\n\t]+)')
        df.columns = df.columns.str.strip()
        
        if 'Timestamp' in df.columns:
            df['Timestamp'] = df['Timestamp'].astype(str).str.replace(r'\s[A-Z]{3}$', '', regex=True)
            df['Timestamp'] = pd.to_datetime(df['Timestamp'], format='mixed', errors='coerce')
            df = df.dropna(subset=['Timestamp'])

        valid_cols = ['Level', 'Timestamp', 'Source', 'EventID', 'Message']
        
        for col in valid_cols:
            if col not in df.columns:
                df[col] = "Brak"

        return df[valid_cols]

class StatefulFeatureExtractor:
    def __init__(self, window='15min'):
        self.window = window
        self.history_buffer = pd.DataFrame()
        self.is_fifo = None  
        self.level_weights = {
            'Krytyczny': 64, 'Critical': 64,
            'Błąd': 16, 'Error': 16,
            'Niepowodzenia inspekcji': 16, 'Audit Failure': 16,
            'Ostrzeżenie': 8, 'Warning': 8,
            'Informacje': 2, 'Information': 2,
            'Sukcesy inspekcji': 2, 'Audit Success': 2,
            'Szczegółowe': 0, 'Verbose': 0,
            'Brak': 0
        }


    def process_chunk(self, df: pd.DataFrame) -> pd.DataFrame:
        if df.empty or 'Timestamp' not in df.columns:
            return df

        if self.is_fifo is None:
            test_size = min(10, len(df))
            first_time = df['Timestamp'].iloc[0]
            last_time = df['Timestamp'].iloc[test_size - 1]
            self.is_fifo = first_time <= last_time  

        combined = pd.concat([self.history_buffer, df], ignore_index=True)
        combined = combined.sort_values('Timestamp').reset_index(drop=True)
        
        combined['Behavioral_Profile'] = combined['EventID'].astype(str) + "_" + combined['Source'].astype(str)
        combined['Profile_Frequency'] = combined.groupby('Behavioral_Profile')['Behavioral_Profile'].transform('count')
        combined = combined.sort_values(['Behavioral_Profile', 'Timestamp']).reset_index(drop=True)
        combined['Time_Since_Last_Event'] = combined.groupby('Behavioral_Profile')['Timestamp'].diff().dt.total_seconds().fillna(0).astype(int)

        raw_lpm = combined.set_index('Timestamp').groupby('Behavioral_Profile')['Source'].rolling(self.window).count()
        combined['logs_per_minute'] = np.nan_to_num(np.log1p(raw_lpm.values)).astype(int)
        
        combined = combined.sort_values('Timestamp').reset_index(drop=True)
        
        hour = combined['Timestamp'].dt.hour
        combined['Hour_Sin'] = np.sin(2 * np.pi * hour / 24.0)
        combined['Hour_Cos'] = np.cos(2 * np.pi * hour / 24.0)
        
        combined['Is_Weekend'] = (combined['Timestamp'].dt.dayofweek >= 5).astype(int)
        combined['Level_Weight'] = combined['Level'].map(self.level_weights).fillna(1).astype(int)
        
        combined['Message_Length'] = combined['Message'].str.len().fillna(0).astype(int)
        combined['Special_Chars_Count'] = combined['Message'].astype(str).str.count(r'[^a-zA-Z0-9\s]').fillna(0).astype(int)
        
        valid_cols = [
            'Level', 'Timestamp', 'Source', 'EventID', 'Message', 
            'logs_per_minute', 'Time_Since_Last_Event', 'Hour_Sin', 'Hour_Cos', 
            'Is_Weekend', 'Level_Weight', 'Message_Length', 'Special_Chars_Count',
            'Profile_Frequency'
        ]

        if self.is_fifo:
            cutoff = combined['Timestamp'].max() - pd.Timedelta(self.window)
            self.history_buffer = combined.loc[
                combined['Timestamp'] >= cutoff, 
                valid_cols 
            ].copy()
            
            result_df = combined.tail(len(df))
            
        else:
            cutoff = combined['Timestamp'].min() + pd.Timedelta(self.window)
            self.history_buffer = combined.loc[
                combined['Timestamp'] <= cutoff, 
                valid_cols 
            ].copy()
            
            result_df = combined.loc[combined['Timestamp'] > cutoff]
            result_df = result_df.sort_values('Timestamp', ascending=False)
            
        return result_df[[c for c in valid_cols if c in result_df.columns]]

    def flush_buffer(self) -> pd.DataFrame:
        if self.history_buffer.empty:
            return pd.DataFrame()
            
        res = self.history_buffer.copy()
        if not self.is_fifo:
            res = res.sort_values('Timestamp', ascending=False)
            
        self.history_buffer = pd.DataFrame()
        return res