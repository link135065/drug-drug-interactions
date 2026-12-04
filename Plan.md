This is a research Project for the ogbl-ddi database. 
The goal of this project is to analyze the drug-drug interactions (DDIs) present in the OGBL-DDI dataset and to develop predictive models that can identify potential DDIs based on various features of the drugs involved.

The steps involved in this project include:
1. Data Preprocessing: using embeddings and looking up features from Wikidata and PubChem to enrich the dataset.
    - possible features to look up include: SMILES, molecular weight, and other chemical properties.
2. Splitting the dataset based on different criteria to create training, validation, and test sets. 
    - (ie. random split, protein-based split, etc.)
3. Models: currently using a Graph Neural Network (GNN) model to predict DDIs, but other models may be explored as well.
    - model(s) must be modular and flexible to allow for easy experimentation with different architectures and hyperparameters.
    - this includes the ability to easily swap out different GNN layers, activation functions
    - the ability to easily adjust the model's hyperparameters such as learning rate, batch size, and number of epochs.
    - the ability to easily switch between different dataset splits.
3. Hyperparameter tuning: experimenting with different hyperparameters to optimize model performance.
    - EMB_DIM = 128 
    - DROPOUT = 0.6  
    - LR = 0.005
    - BATCH_SIZE = 65536
    - EPOCHS = 100
    - Datasplit
    - enriched data or not
    - using just embeddings or using embeddings + features or just features
4. Evaluation: assessing the model's performance using metrics such as Hits@20, Hits@50, and Hits@100. (ROC-AUC and average precision are not used for evaluation.)

