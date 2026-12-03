# Objective
Three-dimensional lithological modelling requires both continuity within stratigraphic units and clear delineation of geological contacts. In a tetrahedral mesh, spatially adjacent nodes may belong to different units, and averaging their features can blur the predicted boundaries. The Dual-GNN model uses a learned stratigraphic scalar field to guide how neighbouring nodes exchange information during lithological classification.
# Methods
A tetrahedral mesh defines the input graph. Each node is represented by its normalised coordinates and a binary feature indicating its side of the mapped fault. A three-layer graph attention network, termed ScalarGNN, first predicts a continuous scalar value at each node from interface and orientation observations. The predicted scalar values is then mapped to a continuous stratigraphic position using internal interface values. These positions determine edge weights, with greater weight assigned to neighbours at similar stratigraphic positions. The weights are normalised over incoming edges and applied in the first layer of a three-layer LithoGNN classifier, which predicts  lithological units at each node.
# Results 
 Experimental results show that the best performance is achieved by using a Graph Attention Network (GAT) for interpolation, scalar value edge-weighting guidance for lithological classification, and a Graph Sampling and Aggregation (GraphSAGE) network for classification. When this method was applied to a real-world case study in the Lingnian area of Guangxi, China, and compared with the Helmholtz Radial Basis Function (HRBF) interpolation method, it was found that our method exhibited greater robustness in complex geological environments.
# Conclusions
The ablation results support using scalar-field-derived edge weights to guide lithological classification in the studied geological setting. The Dual-GNN model produces both a continuous Level field for stratigraphic interpretation and a discrete three-dimensional lithological model on the same mesh.
# Code Description
This document comprises the core source code for graph neural network modelling methods and small scripts for data processing procedures.
## model
models.py defines ScalarGAT and LithoGraphSAGE. scalar_edge_weights.py converts predicted Level values into continuous stratigraphic positions and computes the edge-weighted neighbour features used by the first GraphSAGE layer.
## input
input_graph_data.py reads the mesh and geological observations or loads a cached graph. compute_fault_zone_feature.py derives the fault-side feature from F1.vtk. data_split.py assigns labelled nodes to training, validation and test subsets, and Normalizer.py fits the scalar value transformation using training labels. stratigraphic_column.json specifies the lithological units and their interface values.
## output
utils.py computes regression and classification metrics and exports node coordinates, predicted Level values and predicted lithology labels. 
## loss
ScalarGAT is trained with the sum of the Level mean squared error and an orientation loss. loss_fn.py estimates the local gradient of the predicted scalar field and measures its agreement with observed orientations. LithoGraphSAGE is trained with multiclass cross-entropy.
## train
train.py controls the two-stage training workflow, selects checkpoints by validation loss and tunes the edge-weight parameters on the validation set. config.json specifies the input paths, data split, random seeds, training settings, edge-weight candidates and output directory.
