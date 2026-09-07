import os
import psutil
import threading
import time
import json
import gurobipy as gp
from gurobipy import GRB
from dataclasses import asdict
from typing import Any
from scipy.io import loadmat
from scipy.sparse import csc_matrix, issparse, vstack
from scipy.sparse.csgraph import shortest_path
import numpy as np
from config import GammaParameters, ProjectionParameters, OptimizationParameters
import logging

mat_data = loadmat("data/liverEx_2.mat", squeeze_me=True)  # squeeze to remove singleton dimensions

def maybe_sparse_OG(x):
    return csc_matrix(x) if not issparse(x) else x

def maybe_sparse(x):
    # Force conversion to CSR so we can perform row-slicing/indexing
    from scipy.sparse import issparse, csr_matrix
    return csr_matrix(x)

D = maybe_sparse(mat_data["Dij"])
phi_hat = np.array(mat_data["omf_Vec"]).flatten()
voxel_positions = maybe_sparse(mat_data["neighbors_Mat"])

# V is a list of arrays, each array contains voxel indices for a group
V = mat_data["V"]
tumor_voxels = V[0].astype(int) - 1  # MATLAB is 1-based; convert to 0-based
H_1_voxels = V[1].astype(int) - 1
H_2_voxels = V[2].astype(int) - 1
H_3_voxels = V[3].astype(int) - 1
# get dose matrix only for tumor, organ 1,2 and 3 voxels
D_tumor = D[tumor_voxels]
D_H_1 = D[H_1_voxels]
D_H_2 = D[H_2_voxels]
D_H_3 = D[H_3_voxels]
print(max(phi_hat))
print(min(phi_hat))