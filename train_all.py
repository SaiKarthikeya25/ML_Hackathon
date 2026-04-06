import os

os.system("py -3.10 train_baseline.py")
os.system("py -3.10 train_improved.py")
os.system("py -3.10 train_transformer.py")
os.system("py -3.10 evaluate.py")
