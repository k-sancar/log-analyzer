import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler

class Vectorizer:
    def __init__(self):
        self.preprocessor = ColumnTransformer(
            transformers=[( 
                'num', StandardScaler(), 
                 ['logs_per_minute', 'Time_Since_Last_Event', 'Hour_Sin', 'Hour_Cos', 
                  'Is_Weekend', 'Level_Weight', 'Message_Length', 'Special_Chars_Count',
                  'Profile_Frequency'])
            ],
            remainder='drop' 
        )
        self.is_fitted = False

    def fit_transform(self, df: pd.DataFrame):
        self.is_fitted = True
        return self.preprocessor.fit_transform(df)

    def transform(self, df: pd.DataFrame):
        if not self.is_fitted:
            raise ValueError("Vectorizer must be fitted before calling transform.")
        return self.preprocessor.transform(df)