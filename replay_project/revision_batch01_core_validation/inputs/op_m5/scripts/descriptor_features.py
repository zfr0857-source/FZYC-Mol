"""Fixed non-Morgan RDKit 2D descriptor interface. No model-fitting entry point."""
from common_freeze import ROOT,read
import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from sklearn.base import BaseEstimator,TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

def descriptor_names():
 names=read(ROOT/'protocol/descriptor_names.json')['ordered_names']
 assert len(names)==214 and len(set(names))==214
 assert not any(n.startswith('FpDensityMorgan') for n in names)
 current={n:fn for n,fn in Descriptors._descList};assert all(n in current for n in names)
 return names,current

def calculate_rows(smiles,molecule_ids):
 names,functions=descriptor_names();X=np.full((len(smiles),len(names)),np.nan,dtype=np.float64);errors=[]
 assert len(smiles)==len(molecule_ids)
 for i,s in enumerate(smiles):
  mol=Chem.MolFromSmiles(str(s))
  if mol is None:raise ValueError(f'Invalid frozen structure at row{i}; do not silently drop molecule {molecule_ids[i]}')
  mol=Chem.Mol(mol);Chem.RemoveStereochemistry(mol);mol.RemoveAllConformers()
  for j,name in enumerate(names):
   try:
    val=float(functions[name](mol))
    if np.isfinite(val):X[i,j]=val
    else:errors.append({'row':i,'molecule_id':str(molecule_ids[i]),'descriptor':name,'error':'nonfinite_descriptor','reported_value':str(val)})
   except Exception as e:errors.append({'row':i,'molecule_id':str(molecule_ids[i]),'descriptor':name,'error':type(e).__name__,'message':str(e)})
  if not np.isfinite(X[i]).any():raise ValueError('No calculable descriptors for a frozen molecule; halt rather than drop row')
 return X,errors

class FrozenDescriptorPreprocessor(BaseEstimator,TransformerMixin):
 """Fit only on the current inner training rows or full development data.

 Keep all descriptor slots. All-missing and zero-variance training columns are
 forced to zero also at transform time, even if future values are nonzero.
 No target, evaluation data, supervised screening, PCA, or learned clipping.
 """
 def __init__(self,expected_dimension=214):self.expected_dimension=expected_dimension
 def _array(self,X):
  A=np.array(X,dtype=np.float64,copy=True)
  if A.ndim!=2 or A.shape[1]!=self.expected_dimension:raise ValueError('Frozen descriptor dimension mismatch')
  A[~np.isfinite(A)]=np.nan
  if np.isnan(A).all(axis=1).any():raise ValueError('Entirely missing descriptor row; do not silently replace molecule')
  return A
 def fit(self,X,y=None):
  if y is not None:raise ValueError('Descriptor preprocessing must not consume target labels')
  A=self._array(X);self.n_features_in_=A.shape[1];self.n_fit_rows_=len(A)
  self.imputer_=SimpleImputer(strategy='median',keep_empty_features=True,add_indicator=False,copy=True)
  I=self.imputer_.fit_transform(A);assert I.shape==A.shape and np.isfinite(I).all()
  self.scaler_=StandardScaler(copy=True,with_mean=True,with_std=True);self.scaler_.fit(I)
  self.unsupported_columns_=np.isnan(A).all(axis=0)|(np.ptp(I,axis=0)==0)
  return self
 def transform(self,X):
  if not hasattr(self,'imputer_'):raise RuntimeError('Training-fold preprocessing was not fitted')
  A=self._array(X);Z=self.scaler_.transform(self.imputer_.transform(A));Z[:,self.unsupported_columns_]=0.
  if not np.isfinite(Z).all() or np.max(np.abs(Z),initial=0)>np.finfo(np.float32).max:raise FloatingPointError('Unrepresentable transformed value; halt and report, never retune from test results')
  assert Z.shape==A.shape
  return np.asarray(Z,dtype=np.float64)

def synthetic_selfcheck():
 X=np.array([[1,np.nan,7,np.nan],[3,2,7,np.nan],[5,4,7,np.nan]],float)
 p=FrozenDescriptorPreprocessor(expected_dimension=4).fit(X)
 before=(p.imputer_.statistics_.copy(),p.scaler_.mean_.copy(),p.scaler_.scale_.copy())
 test=np.array([[1e6,1e6,9,99],[np.nan,np.inf,7,np.nan]])
 Z=p.transform(test)
 assert Z.shape==(2,4) and np.isfinite(Z).all() and np.array_equal(Z[:,2:],np.zeros((2,2)))
 assert all(np.array_equal(a,b) for a,b in zip(before,[p.imputer_.statistics_,p.scaler_.mean_,p.scaler_.scale_]))
 try:FrozenDescriptorPreprocessor(4).fit(X,np.array([0,1,0]))
 except ValueError:pass
 else:raise AssertionError('Labels should be rejected by preprocessor')
 A,err=calculate_rows(['F[C@H](Cl)Br','F[C@@H](Cl)Br'],['toy_R','toy_S'])
 assert not err and np.array_equal(A[0],A[1])
 return {'synthetic_preprocessor_fits':1,'real_data_preprocessor_fits':0,'classifier_fits':0,'external_data_reads':0,'fixed_dimensions_and_empty_columns':True,'no_test_statistics_update':True,'preprocessor_rejects_y':True,'stereo_annotation_invariance_checked':True}
