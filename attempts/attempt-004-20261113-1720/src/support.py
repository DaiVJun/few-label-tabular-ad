import sys
from project_paths import ROOT
sys.path.insert(0,str(ROOT))
from src.data.benchmark import deny_truth,load_features,load_cases,dataset
from src.baselines.run import profiles,predict,load_scores
sys.addaudithook(deny_truth)
