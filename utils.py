# Utility functions for feature extraction, feedback, etc.
import numpy as np

def extract_features_from_timings(timings):
    # Pad/cut to 32 features (to match model input)
    features = np.array(timings)
    if len(features) < 32:
        features = np.pad(features, (0, 32 - len(features)), 'constant')
    else:
        features = features[:32]
    return features.tolist()

# More utilities can be added as needed
