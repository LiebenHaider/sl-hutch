import importlib

MODULE_PATH = "experiments/nodags_masked_estimators"
resblock_mod = importlib.import_module(MODULE_PATH)

print(resblock_mod)