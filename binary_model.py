from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from xgboost import XGBClassifier

SEED = 261016
REPEATS = 10
FOLDS = 5
INNER = 4
SETS = {}

class Ratios(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        return self


def build(name,algorithm):
 feats=SETS[name]; cat=[c for c in feats if c in ['Race','Marriage']]; num=[c for c in feats if c not in cat]
 trans=[('num',Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler())]),num)]
 if cat: trans.append(('cat',Pipeline([('impute',SimpleImputer(strategy='most_frequent')),('encode',OneHotEncoder(handle_unknown='ignore',sparse_output=False))]),cat))
 prep=ColumnTransformer(trans,remainder='drop')
 if algorithm=='XGB':
  est=XGBClassifier(objective='binary:logistic',eval_metric='logloss',tree_method='hist',n_jobs=1,random_state=SEED,subsample=.8,colsample_bytree=.8,scale_pos_weight=1)
  grid=[{'model__max_depth':[1],'model__n_estimators':[100],'model__learning_rate':[.05],'model__reg_lambda':[10.]},
        {'model__max_depth':[2],'model__n_estimators':[100],'model__learning_rate':[.05],'model__reg_lambda':[10.]},
        {'model__max_depth':[2],'model__n_estimators':[200],'model__learning_rate':[.03],'model__reg_lambda':[5.]}]
 elif algorithm=='Ridge':
  est=LogisticRegression(solver='lbfgs',l1_ratio=0,max_iter=10000,random_state=SEED,tol=1e-7)
  grid={'model__C':[.01,.1,1.,10.]}
 else:
  est=LogisticRegression(solver='saga',max_iter=20000,random_state=SEED,tol=1e-5)
  grid={'model__C':[.1,1.],'model__l1_ratio':[.25,.75]}
 return Pipeline([('ratios',Ratios()),('prep',prep),('model',est)]),grid

def tune(X,y,name,alg,cv):
 p,g=build(name,alg)
 search=GridSearchCV(p,g,cv=cv,scoring='roc_auc',n_jobs=1,error_score='raise',refit=True)
 return search.fit(X,y)
