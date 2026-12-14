# Mushroom Classification & XGBoost Hyperparameter Tuning with Response Surface Methodology

This project aims to classify mushrooms as either poisonous or edible using an XGBoost model and the UCI Mushroom dataset. To improve the challenge for the XGBoost model, `odor` was removed as a feature. To predict and improve the performance of the model, factorial experimental design is used to create a Response Surface Methodology model to find the ideal `max_depth` and `learning_rate` hyperparameters to maximize F1 score.

---

## 1. Setup

### Software Versions Used
* Python 3.14.4
* R 4.6.0

### Python Dependencies
Install the required Python libraries:
```bash
pip install numpy pandas matplotlib scikit-learn xgboost
```
* `numpy`
* `pandas`
* `matplotlib`
* `scikit-learn`
* `xgboost`

### R Dependencies
Install the required R packages if needed:
```bash
Rscript -e 'install.packages(c("tidyverse", "broom", "nortest", "car", "rsm"), repos="https://r-project.org")'
```
* `tidyverse`
* `broom`
* `nortest`
* `car`
* `rsm`

### Hardware Assumptions
No special hardware required

---

## 2. Inputs

Make sure the following files are placed in the same root working directory before running any scripts:

* `mushroom.csv` - Contains the UCI Mushroom dataset
* `xgboost_model.py` - Reads the Mushroom dataset (excluding `odor`) and runs 35 XGBoost models at specific hyperparameters to predict whether a mushroom is edible or poisonous. Stores the XGBoost models' performance results in `modeloutputs.csv`
* `modeloutputs.csv` - Contains the performance results of the 35 XGBoost models at given hyperparameters
* `rsm_analysis.R` - Reads the model outputs file and creates an RSM model to predict the optimal XGBoost `max_depth` and `learning_rate` hyperparameters

---

## 3. Execution

1. Run the python script to test the 35 XGBoost models and populate `modeloutputs.csv` with the run results

```bash
python xgboost_model.py
```

2. Run the R script to create the Response Surface Methodology model and determine the optimal `max_depth` and `learning_rate` hyperparameters (which can be found in the terminal output)

```bash
Rscript rsm_analysis.R
```

3. Verify the optimal hyperparameters by updating `OPTIMAL_DEPTH` and `OPTIMAL_LEARN` at the top of the python script (`max_depth` needs to be rounded to the nearest whole number). Then, rerun the python script to see how they perform.

```bash
python xgboost_model.py
```

---

## 4. Expected Output

### Terminal Outputs

* `xgboost_model.py` - Outputs the run info for each XGBoost model in the terminal, along with the performance of the final optimized model. 
* `rsm_analysis.R` - Outputs the results of the statistical analysis, such as an ANOVA, Anderson-Darling test, and the multiple R-squared. Also outputs the optimal `max_depth` and `learning_rate` for use in the python script.

### Data Outputs

* `modeloutputs.csv` - Contains run info for the 35 XGBoost models from the most recent execution of `xgboost_model.py`

### Graph Outputs

* `Optimal_Feature_Importance.png` - Created by `xgboost_model.py` to show the importance of dataset features for the optimal model
* `rsm_contour.png` - Created by `rsm_analysis.R` to show the predicted F1 score based on `max_depth` and `learning_rate`
* `rsm_equal_variance.png` - Created by `rsm_analysis.R` to check the assumption of equal variance to make sure the analysis is valid
* `rsm_normal_residuals.png` - Created by `rsm_analysis.R` to check the assumption of normal residuals to make sure the analysis is valid

---

## 5. Known Limitations

* Despite F1 score being bounded between 0 and 1, the Response Surface Methodology model can sometimes inappropriately predict F1 values slightly above 1. In the future, a logistic regression model could be a better solution instead of RSM.
* To avoid training the 35 XGBoost models again, `rsm_analysis.R` can be run without first running `xgboost_model.py` as long as the data in `modeloutputs.csv` is still there from previous test runs.