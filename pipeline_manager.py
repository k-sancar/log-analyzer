from pathlib import Path
import queue
import threading
import pandas as pd
import joblib
import os
from reader import get_reader
from parser import RegexParser, StatefulFeatureExtractor
from config_manager import ConfigManager
from vectorizer import Vectorizer
from classifier import MLClassifier

class PipelineManager(threading.Thread):
    def __init__(self, file_path: str, model_path: str = "model_bundle.pkl", train_limit_mb: int = 500, force_train: bool = False):
        super().__init__()
        self.file_path = file_path
        self.model_path = model_path
        self.train_limit_bytes = train_limit_mb * 1024 * 1024
        self.force_train = force_train
        self.message_queue = queue.Queue()
        self._stop_event = threading.Event()
        self.file_ext = Path(file_path).suffix.lstrip('.').lower()
        self.all_anomalies_frames = []
        self.total_processed_logs = 0

        config = ConfigManager()
        self.parser = RegexParser(**config.get_parser_config(self.file_ext))
        self.extractor = StatefulFeatureExtractor()
        
        self.vectorizer = Vectorizer()
        self.classifier = MLClassifier()
        self._debug_printed = False

        if not self.force_train and os.path.exists(self.model_path):
            try:
                bundle = joblib.load(self.model_path)
                self.vectorizer = bundle['vectorizer']
                self.classifier = bundle['classifier']
            except Exception as e:
                print(f"[Warning] Failed to load model bundle. Proceeding with training. Error: {e}")

    def stop(self):
        self._stop_event.set()

    def run(self):
        reader = get_reader(self.file_path)
        processed_bytes = 0
        total_anomalies = 0
        training_buffer = []

        self.message_queue.put({"status": "info", "msg": "Began analysis..."})

        for chunk in reader.read_logs(chunk_size=10000):
            if self._stop_event.is_set():
                self.message_queue.put({"status": "info", "msg": "Analysis interrupted by user."})
                break

            chunk_bytes = chunk.memory_usage(deep=True).sum()
            processed_bytes += chunk_bytes

            parsed_df = self.parser.parse(chunk)
            self.total_processed_logs += len(parsed_df)
            featured_df = self.extractor.process_chunk(parsed_df)

            if not self.classifier.is_trained or self.force_train:
                training_buffer.append(featured_df)
                
                self.message_queue.put({
                    "status": "progress",
                    "mb_processed": round(processed_bytes / (1024 * 1024), 2),
                    "anomalies_found": total_anomalies,
                    "mode": "Buffering (Training Phase)"
                })

                if processed_bytes >= self.train_limit_bytes:
                    total_anomalies += self._execute_training_phase(training_buffer)
                    training_buffer.clear() 
                    self.force_train = False 
            else:
                total_anomalies += self._execute_scan_phase(featured_df)
                
                self.message_queue.put({
                    "status": "progress",
                    "mb_processed": round(processed_bytes / (1024 * 1024), 2),
                    "anomalies_found": total_anomalies,
                    "mode": "Scanning"
                })

        flushed_df = self.extractor.flush_buffer()
        if not flushed_df.empty:
            if not self.classifier.is_trained or self.force_train:
                training_buffer.append(flushed_df)
            else:
                total_anomalies += self._execute_scan_phase(flushed_df)

        if training_buffer and (not self.classifier.is_trained or self.force_train):
            self.message_queue.put({"status": "info", "msg": "Reached EOF. Starting training on accumulated data..."})
            total_anomalies += self._execute_training_phase(training_buffer)
            training_buffer.clear()
            self.force_train = False

        self.message_queue.put({"status": "done", "msg": f"Analysis completed. Found {total_anomalies} anomalies."})

    def _execute_training_phase(self, buffer_list: list) -> int:
        self.message_queue.put({"status": "info", "msg": "Training model on accumulated data..."})
        
        full_train_df = pd.concat(buffer_list, ignore_index=True)
        matrix = self.vectorizer.fit_transform(full_train_df)
        self.classifier.train(matrix, force=True)
            
        predictions, scores = self.classifier.scan(full_train_df, matrix)
        return self._register_anomalies(full_train_df, predictions, scores)
    
    def _execute_scan_phase(self, df: pd.DataFrame) -> int:
        matrix = self.vectorizer.transform(df)
        predictions, scores = self.classifier.scan(df, matrix)
        return self._register_anomalies(df, predictions, scores)

    def _register_anomalies(self, df: pd.DataFrame, predictions, scores) -> int:
        df['Is_Anomaly'] = predictions
        df['Anomaly_Score'] = scores
        
        mask = df['Is_Anomaly'] == -1
        anomalies_df = df[mask]
        
        if not anomalies_df.empty:
            self.all_anomalies_frames.append(anomalies_df.copy())
            
        return len(anomalies_df)