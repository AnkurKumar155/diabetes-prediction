from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from model import FEATURES, ZERO_AS_MISSING, prepare, train

DATASET = Path(__file__).with_name("diabetes.csv")
INPUTS = [
    ("♙", "Pregnancies", 5, 0, 1),
    ("♧", "Glucose (mg/dL)", 166, 0, 1),
    ("♥", "Blood Pressure (mmHg)", 72, 0, 1),
    ("⌁", "Skinfold Thickness (mm)", 19, 0, 1),
    ("✎", "Insulin (µU/mL)", 175, 0, 1),
    ("▣", "BMI (kg/m²)", 25.8, 0.0, 0.1),
    ("⚿", "Diabetes Pedigree Function", 0.587, 0.0, 0.001),
    ("▤", "Age (years)", 51, 21, 1),
]
BENCHMARK = [
    ("Logistic Regression", "71.43%", "60.87%", "51.85%", "56.00%"),
    ("Decision Tree", "75.32%", "68.18%", "55.56%", "61.22%"),
    ("Random Forest", "72.73%", "62.00%", "57.41%", "59.62%"),
]
MODEL_NAMES = {
    "RandomForestClassifier": "Random Forest",
    "DecisionTreeClassifier": "Decision Tree",
    "LogisticRegression": "Logistic Regression",
    "SVC": "SVM",
    "LinearSVC": "Linear SVM",
}
NAV = {
    "Home": "⌂",
    "About Project": "▥",
    "Model Performance": "◈",
    "Dataset": "▤",
    "Conclusion": "▥",
}
# The header illustration is cropped from the supplied dashboard mockup.
ARTWORK = (
    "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"from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st

from model import FEATURES, ZERO_AS_MISSING, prepare, train

DATASET = Path(__file__).with_name("diabetes.csv")
INPUTS = [
    ("♙", "Pregnancies", 5, 0, 1),
    ("♧", "Glucose (mg/dL)", 166, 0, 1),
    ("♥", "Blood Pressure (mmHg)", 72, 0, 1),
    ("⌁", "Skinfold Thickness (mm)", 19, 0, 1),
    ("✎", "Insulin (µU/mL)", 175, 0, 1),
    ("▣", "BMI (kg/m²)", 25.8, 0.0, 0.1),
    ("⚿", "Diabetes Pedigree Function", 0.587, 0.0, 0.001),
    ("▤", "Age (years)", 51, 21, 1),
]
BENCHMARK = [
    ("Logistic Regression", "71.43%", "60.87%", "51.85%", "56.00%"),
    ("Decision Tree", "75.32%", "68.18%", "55.56%", "61.22%"),
    ("Random Forest", "72.73%", "62.00%", "57.41%", "59.62%"),
]
MODEL_NAMES = {
    "RandomForestClassifier": "Random Forest",
    "DecisionTreeClassifier": "Decision Tree",
    "LogisticRegression": "Logistic Regression",
    "SVC": "SVM",
    "LinearSVC": "Linear SVM",
}
NAV = {
    "Home": "⌂",
    "About Project": "▥",
    "Model Performance": "◈",
    "Dataset": "▤",
    "Conclusion": "▥",
}
# The header illustration is cropped from the supplied dashboard mockup.
ARTWORK = (
    "UklGRkoKAABXRUJQVlA4ID4KAABwLACdASqmAFIAPnk2lkekoyIhKjJMcJAPCUAZIRCy3TFJ1YA9bT15bfbzEeax"
    "p3e9MV7n+q8M/Kz73l0HD/VH+B67f5vvv4AXs/ehQBfUfz2fmfNP7B8t94fdAD+df5T1iv8ny9/W/o9dbg6Y071p"
    "vmO8eFM371YjrQpHp0W0UJwp/Ctu+ASEjmc57lfdPagVGEcMn2sjEiwUZu92oX0g+GbxN53tzdA8wOZUXrrfKvR/"
    "uz6xrEch4I+quthxJrgP7BOea/n5j+3Kht+sM7laYPGgKnGIm7+ND8q6o/Jtd6G4WvN9d20W1ePPXhpsvmU/nbrr"
    "2iooMgLRO22LMkMicXvOSBydOcYouqZhs5tAueH/klRLg/tJYCZTPKy8VDcLAr8PtDZqY6vgszixGJVL/oSicvOZ"
    "/BZgl72AML3r1qEvd7SBE7MpI8Ju8C1CLh7jOKPzfwvsS+0vnFjVRXHsj0uw23cqYJ3vchBAAP7+k6sVnXeYjq4N"
    "kxC+T5JX76W/CqWXu2p7yjUPFk+F3SZnJHC8bnXFeLD5PoNAUnr5txL+kWOy1zq6yzDfvkgZaL7pIO07KqozzObc"
    "nS7mGPSI6l6VVhrIVyLvuH+z9DeKaoLqeonAvFERW5+Yq79qLTCo+RBOqOgFhQVdILMXlHtm/asJQR1ancadI8/U"
    "q94lMERewtYqKgrOzZR6dYprueM1VoWNJ1RVbWhMmUOmxLORrb8B5/xUGTr1AOD9KZV5sKQ93QE+MA8DfZfHg2la"
    "qD/RR79VoFliaDDNIy9rlyNOWuJG/JI+1Z5FgcqyuYsnO0OdPCOIqsj8YW7CsrXVB/vo0n3zgWJ/li6CsRm8Wc7r"
    "izsoPNvSoGO59r8Ds/eZMotMVuI9HDTXhWwiNnwygowlNu0MMNbcCR7eF3D+9GgFfY7ZeNrf1zj7c1nT7ZFqzL6D"
    "Bm0J8IGLqYOyHCPbH+Am+oYVvkb/E4cn5qwczqYgQ9JpAtlEWA0eCg51uKbotNTf9RaPN1FE6b7rtX1/L+u5ulgW"
    "mTrGSb4rPy3KYAswSTP7VnTjWtPG8Q1IzanZYjkt3ZQouMdwhRDII1JRKZW5TFcmrTsHqHnSzn7T4fQsmheTM/RU"
    "viIJR/qRXETGgs3jkeGOQu4Kc8HkZMKE/Uv6JOiTkZIaGKk7dyT47ZHncyXayL3c0g/wF6MgaiVvhHKNcAmzK+kk"
    "BjYyKfbnkuZWM6Xc9E798Qgt3P+j8ocdYEUOnczogMGuQlQkGSQrqVbjkPHr6ncm8X8yoAFpSsuINlL08vT+1mRX"
    "N039HKqADiS5tiPj5YxqC6ag4oikQRvqls7PZfWFJM8toH2BsgEdq0zXR7yu7tupTK+t15zlhpYe8J+tg9wHfYhU"
    "OZd8Jw7ahLWNFCaGq0OtRBHmK9Pan6xQaC9cn1I3iEAuJjlfdHaWYYGNdydftpEt7q6RK9i5mvklZX62bDUyDmXs"
    "WpD/lilqiZvq5rMRTzeOfr/MRIfShJwbcp6z48+r0LREo5nJ/MC9VXnARZeTUtrbap0IzTPV8W1f9gf+yNreZ0mD"
    "VUFGHS/6mtdocZHxZF042DGtpfUkccjH1zUMy74o1+E2Mt32y5aEyTzAY/2/3e+BoBx91W0FjZuwSqydjcbw+JPj"
    "am/Hi/wRj1wNfRaAwgVCQ7pkjDG5VX01zZgdX7XPX3qU7WtJfUfxBaBKwtzHyt2tmYhEh9ZX1C3N3tBw9p1fNBcu"
    "nvlHXoZ8Ky2SbnjHRE3dUzWI+KIO2o/JuW/2RpPSLHsme5/nJT4Fy13xddWI2geX7AETiftaeZLhRrF6hKwvN7s8"
    "J5b8ZwBua3XuEGx6anS99rKPQe30NUoW0lMH3dUS+LBzw6axvCxJ/SlJOLNP9ardrboMlBzuxpxPSpVUoKMgQgY1"
    "a7RbUQIIlfaip3d7Sqk0MMGNZ+YYiBec4b5JDj9/PPwqhN5ndEDMw4z0FQaD+iT+LF1k+YohQYklXDBWfZPURZAn"
    "Ke/ltBzOt+2Iv6T3laIAM2L+S8tYH1j9WpCoZY/6s0mD6ReQc0vWU68877S6bt8NzPcU02NszF9kGvRhMZqxsJqW")
