'embedding' directory contains:
  1. The files which implements the embedding from LORD rule set.
  2. The files run_*.py that do experiments for algorithms running on the generated LORD embedding


'org_embed' directory contains:
  1. The files run_*.py that do experiments for algorithms running on the data which combine the original data and the corresponding generated LORD embedding


'other_algs' directory contains:
  1. The files run_*.py that do experiments for algorithms running on the original data


The 'lord_proxy' directory contains: 
  1. lord.jar is the built LORD written in Java, 
  2. lord.py is a LORD proxy written in python
  3. utilities.py


LORD PROXY Package dependencies:
  1. Be sure that Java 1.8 or newer be installed on your machine
  2. Python package: jpype, sklearn, pandas
  
  
Example python files to run Java-written LORD:
  - run_lord.py:  this is a tutorial to run LORD for cross-validation
  - info_base_usage: this is a tutorial to use the data structure used by LORD for querying the frequency of a set of feature values (the support count of an itemset)
  - run_lord_export_onehot.py: this is a tutorial to run LORD for cross-validation and export the rule set and train/test dataset in form of one-hot encoding (each distinct feature value is represented in a one-hot code)



