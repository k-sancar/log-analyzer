import os
import pandas as pd
from sklearn.ensemble import IsolationForest

class MLClassifier:
    def __init__(self, contamination= 0.01, random_state=42, free_cores=2):
        total_cores = os.cpu_count() or 4
        safe_jobs = max(1, total_cores - free_cores)
        
        self.model = IsolationForest(
            contamination=contamination, 
            random_state=random_state,
            n_jobs=safe_jobs 
        )
        self.is_trained = False
        self.vectorizer = None

    def train(self, vectorized_data, force = False):
        if self.is_trained and not force:
            print("Model is already trained. Skipping retraining.")
            return

        print(f"Starting baseline profile training on {vectorized_data.shape[0]} logs...")
        self.model.fit(vectorized_data)
        self.is_trained = True
        print("Training completed successfully.")

    def scan(self, df_chunk: pd.DataFrame, vectorized_data):
        if not self.is_trained:
            raise ValueError("Cannot scan. Model has not been trained yet!")
        
        predictions = self.model.predict(vectorized_data)
        scores = self.model.decision_function(vectorized_data)
        
        if 'Level_Weight' in df_chunk.columns:
            critical_mask = df_chunk['Level_Weight'] >= 8
            
            predictions[critical_mask] = -0.5
            
            scores[critical_mask] = -0.5 

        return predictions, scores

    def export_anomalies_to_txt(self, anomalies_df: pd.DataFrame, output_path: str, anomalies_matrix=None, feature_names=None):
        if anomalies_df.empty:
            return

        if 'Anomaly_Score' in anomalies_df.columns:
            anomalies_df = anomalies_df.sort_values('Anomaly_Score')

        directory = os.path.dirname(output_path)
        if directory:  
            os.makedirs(directory, exist_ok=True)

        with open(output_path, 'a', encoding='utf-8') as f:
            for i, (_, row) in enumerate(anomalies_df.iterrows()):
                score = row.get('Anomaly_Score', 'None')
                if isinstance(score, float):
                    score = f"{score:.4f}"

                f.write(f"Timestamp:   {row.get('Timestamp', 'None')}\n")
                f.write(f"EventID:     {row.get('EventID', 'None')}\n")
                f.write(f"Score:       {score}\n")
#               f.write(f"Top 3 anomaly reasons (SHAP): {shap_explanations[i]}\n")
                f.write(f"Message:     {row.get('Message', 'None').strip()}\n")
                f.write("-" * 80 + "\n")