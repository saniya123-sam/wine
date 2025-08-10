

import joblib as jb
import numpy as np
model = jb.load('redwine_model.keras')
result = model.predict(np.array([[7.8,0.61,0.29,1.6,0.114,9.0,29.0,0.9974,3.26,1.56,9.1]]))

print("Predicted Quality=", result)