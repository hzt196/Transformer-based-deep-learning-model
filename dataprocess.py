import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import Dataset, random_split
import datetime

class RespirationDataProcessor:
    def __init__(self, file_path, seq_length=200, features_to_use=None):
        """
        Initialize the data processor.

        Args:
        file_path: Path to the data file
        seq_length: Sequence length
        features_to_use: List of feature column names to use, if None uses all features
        """
        self.seq_length = seq_length
        self.scalers = {}
        # Updated feature list to match actual data format (18 columns: timestamp + 16 raw features + 1 new feature)
        self.feature_columns = [
            'timestamp', # Timestamp
            'I0',   # Airflow
            'I1',   # Abdomen pressure band voltage
            'I2',   # Chest pressure band voltage
            'I3',   # Abdomen X-axis angle
            'I4',   # Abdomen Y-axis angle
            'I5',   # Abdomen Z-axis angle
            'I6',   # Abdomen X-axis position
            'I7',   # Abdomen Y-axis position
            'I8',   # Abdomen Z-axis position
            'I9',   # Chest X-axis angle
            'I10',  # Chest Y-axis angle
            'I11',  # Chest Z-axis angle
            'I12',  # Chest X-axis position
            'I13',  # Chest Y-axis position
            'I14',  # Chest Z-axis position
            'I15',   # Respiratory pressure
            'NewFeature' # New feature
        ]

        # Set features to use
        if features_to_use is None:
            self.features_to_use = self.feature_columns
        else:
            # Ensure specified features exist in feature_columns
            for feature in features_to_use:
                if feature not in self.feature_columns:
                    raise ValueError(f"Feature {feature} does not exist in feature list")
            self.features_to_use = features_to_use
            print(f"Will only use the following features: {self.features_to_use}")

        self.raw_df = self._load_data(file_path)
        self.processed_data = self._preprocess_data()

    def _load_data(self, file_path):
        """Load and validate data format"""
        try:
            # Define columns to use for new file format
            # Timestamp(ms) is column 1, Value1-16 are columns 2-17, Value21 is column 22
            # In pandas indices: 0, 1-16, 21
            cols_to_use_indices = [0] + list(range(1, 17)) + [21]

            # Read all column headers
            headers = pd.read_csv(file_path, nrows=0).columns.tolist()

            # Select column names based on indices
            cols_to_use_names = [headers[i] for i in cols_to_use_indices]

            # Load data with selected columns
            df = pd.read_csv(file_path, usecols=cols_to_use_names, low_memory=False)

            # Rename columns to internal names
            df.columns = self.feature_columns

        except Exception as e:
            print(f"Error reading CSV file: {e}, trying legacy loading logic...")
            try:
                # Try to read CSV directly (assuming correct column names already exist)
                df = pd.read_csv(file_path)

                # Check if column count matches
                if len(df.columns) == len(self.feature_columns):
                    # If column count matches but names don't, rename columns directly
                    df.columns = self.feature_columns
                elif len(df.columns) != len(self.feature_columns):
                    print(f"Warning: CSV column count ({len(df.columns)}) does not match expected count ({len(self.feature_columns)})")

                    # Try reading without header
                    df = pd.read_csv(file_path, header=None, names=self.feature_columns)

            except Exception as e2:
                print(f"Legacy loading logic also failed: {e2}")
                raise e2

        # Select only the columns we want to use from raw DataFrame
        if hasattr(self, 'features_to_use') and len(self.features_to_use) < len(self.feature_columns):
            print(f"Filtering {len(self.features_to_use)} features from {len(self.feature_columns)} total features")
            df = df[self.features_to_use]

        print(f"Successfully loaded data with shape: {df.shape}")
        print(f"Data columns: {df.columns.tolist()}")
        return df

    def _preprocess_data(self):
        """Data preprocessing pipeline"""
        processed = np.zeros((self.raw_df.shape[0], len(self.features_to_use)))

        # Normalize each feature separately
        for i, col in enumerate(self.features_to_use):
            if col == 'timestamp':
                # Convert timestamp to numeric and normalize
                # Assuming timestamp format is YYYYMMDD_HH_MM_SS_MS
                try:
                    # Try to convert timestamp to numeric
                    timestamps = []
                    for ts in self.raw_df[col]:
                        if isinstance(ts, str):
                            # Parse timestamp string
                            parts = ts.split('_')
                            if len(parts) >= 5:
                                date_str = parts[0]
                                hour = int(parts[1])
                                minute = int(parts[2])
                                second = int(parts[3])
                                ms = int(parts[4]) if len(parts) > 4 else 0

                                year = int(date_str[:4])
                                month = int(date_str[4:6])
                                day = int(date_str[6:8])

                                dt = datetime.datetime(year, month, day, hour, minute, second, ms*1000)
                                # Convert to unix timestamp (seconds)
                                timestamps.append(dt.timestamp())
                            else:
                                # If not expected format, try to convert to float
                                timestamps.append(float(ts))
                        else:
                            # If already numeric type
                            timestamps.append(float(ts))

                    timestamps = np.array(timestamps).reshape(-1, 1)
                    scaler = MinMaxScaler()
                    processed[:, i] = scaler.fit_transform(timestamps).flatten()
                    self.scalers[col] = scaler
                except (ValueError, TypeError) as e:
                    print(f"Warning: Timestamp column cannot be converted to numeric, using row indices instead: {e}")
                    # If conversion fails, use row indices as fallback
                    indices = np.arange(len(self.raw_df)).reshape(-1, 1)
                    scaler = MinMaxScaler()
                    processed[:, i] = scaler.fit_transform(indices).flatten()
                    self.scalers[col] = scaler
            else:
                # Normalize other features normally
                scaler = MinMaxScaler()
                # Convert pandas Series to numpy array then reshape
                feature_values = np.array(self.raw_df[col])
                processed[:, i] = scaler.fit_transform(
                    feature_values.reshape(-1, 1)
                ).flatten()
                self.scalers[col] = scaler

        return processed

    def create_datasets(self, split_ratios=(0.7, 0.15, 0.15)):
        """Create training, validation, and test datasets"""
        assert sum(split_ratios) == 1.0, "Split ratios must sum to 1"

        total_samples = len(self.processed_data) - self.seq_length
        train_size = int(split_ratios[0] * total_samples)
        val_size = int(split_ratios[1] * total_samples)
        test_size = total_samples - train_size - val_size

        # Create full dataset
        full_dataset = SequenceDataset(self.processed_data, self.seq_length)

        # Split sequentially to maintain temporal continuity
        train_dataset = Subset(full_dataset, range(0, train_size))
        val_dataset = Subset(full_dataset, range(train_size, train_size+val_size))
        test_dataset = Subset(full_dataset,
                            range(train_size+val_size, total_samples))

        return train_dataset, val_dataset, test_dataset

    def create_full_dataset(self):
        """Create a dataset containing all data without splitting"""
        return SequenceDataset(self.processed_data, self.seq_length)

class SequenceDataset(Dataset):
    """Time series dataset class"""
    def __init__(self, data, seq_length):
        self.data = data.astype(np.float32)
        self.seq_length = seq_length

    def __len__(self):
        return len(self.data) - self.seq_length

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError("Index out of dataset range")
        x = self.data[idx:idx+self.seq_length]
        y = self.data[idx+self.seq_length]
        return x, y

class Subset(Dataset):
    """Dataset subset with index checking"""
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = indices

    def __getitem__(self, idx):
        return self.dataset[self.indices[idx]]

    def __len__(self):
        return len(self.indices)
