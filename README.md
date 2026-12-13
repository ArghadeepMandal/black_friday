# Black Friday Sales Prediction

Predict how much a customer will spend (Purchase) on a product during a Black Friday sale, using customer details, product categories and the past purchase behaviour of each product and each user. The final model is a LightGBM regressor with product and user statistics and reaches a validation RMSE of about 2,500, compared with about 4,610 for a plain Linear Regression.

## 1. Problem statement

A retail company wants to understand customer purchase behaviour (specifically, purchase amount) against different products during a Black Friday sale. Given information about the customer and the product, the task is to predict the purchase amount.

Task: regression, predicting Purchase for every row of the test set.
Metric used in this project: RMSE (root mean squared error). Lower is better.
## 2. Dataset
### File	Rows	Description
train_1.csv	550,068	Customer, product and the target Purchase
test_1.csv	233,599	Same columns, no target
sample_submission_V9Inaty.csv	233,599	Format of the submission file
Column	Meaning
User_ID	Unique identifier of the customer
Product_ID	Unique identifier of the product
Gender	Gender of the customer
Age	Age group (0-17, 18-25, 26-35, 36-45, 46-50, 51-55, 55+)
Occupation	Occupation code of the customer
City_Category	City category (A, B, C)
Stay_In_Current_City_Years	Years the customer has lived in the current city (0, 1, 2, 3, 4+)
Marital_Status	0 = unmarried, 1 = married
Product_Category_1/2/3	Category codes of the product
Purchase	Target: purchase amount

### What the data shows:

There are no duplicate rows. Product_Category_2 is missing in about 31% of rows and Product_Category_3 in about 70%. A missing value means the product has no second or third category.
Every test user appears in the training data. Almost every test product does too (61 test rows have a product not seen in training).
The product matters most. Purchases of the same product vary by about 2,370 (standard deviation), versus about 5,020 across all rows.
Product_Category_1 has a huge effect: the average purchase ranges from about 37 (category 19) to about 19,700 (category 10).
## 3. Approach
Inspection and cleaning: check duplicates, missing values, and how users and products in test relate to train. No rows are removed.
Exploratory analysis: purchase distribution, customers by age group and city, average purchase by product category, gender and city.
Feature engineering:
Ordered columns (Age, city, stay length) become ordered numbers. Gender becomes 0/1.
Missing Product_Category_2 and Product_Category_3 become -1, plus a count of how many categories the product has.
Product_ID and User_ID are not used as plain numbers. Instead each product and each user gets the mean, median, standard deviation and count of their past purchases.
For training rows these statistics are built out-of-fold, so a row never sees its own purchase (no leakage).
Validation: 5-fold cross-validation where the statistics are rebuilt inside every fold.
Final model: LightGBM trained on all training data. Predictions are clipped at 0 because a purchase cannot be negative.
## 4. Results
Approach	RMSE
Predicting the average purchase	5,013
Version 1: Linear Regression	4,610
LightGBM, raw features only	2,656
LightGBM with product and user statistics	2,509
Final pipeline, 5-fold cross-validation	2,500

Per-fold RMSE of the final pipeline: 2,510, 2,506, 2,491, 2,505, 2,486.

## 5. Important fixes: what was wrong in version 1
### Problem in version 1	Why it was wrong	Fix
1	Product_ID digits scaled and used as a number	The ID has no numeric meaning, so the strongest signal in the data was wasted	Per-product purchase statistics
2	User_ID label-encoded and used as a number	Same problem	Per-user purchase statistics
3	Linear Regression only	It cannot learn product and category effects. With 80% of the data instead of 30% it improved only from 4,614 to 4,610	LightGBM
4	test_size=0.70	Trained on only 30% of the data	5-fold cross-validation
5	Missing categories filled with 0	Looks like a real category and hides the "no extra category" information	-1 plus a category count
6	Seaborn calls such as countplot(train['Age'])	Raise errors on current seaborn	Updated plotting code
7	Unused imports and hard-coded / paths	Clutter and not runnable elsewhere	Relative paths, cleaned imports
## 6. How to run
bash
git clone <your-repo-url>
cd <repo-name>
pip install pandas numpy scikit-learn lightgbm matplotlib seaborn jupyter
jupyter notebook BlackFriday_corrected.ipynb

Keep train_1.csv, test_1.csv and sample_submission_V9Inaty.csv in the same folder as the notebook. Running all cells prints the validation scores and writes my_submission_purchase_improved.csv. The full run takes a few minutes because of the cross-validation.

## 7. Repository structure
├── BlackFriday_corrected.ipynb           # final notebook, split into steps
├── train_1.csv
├── test_1.csv
├── sample_submission_V9Inaty.csv
├── my_submission_purchase_improved.csv   # predictions for the test set
└── README.md

If you keep the first notebook (black-friday-sales-prediction-analytics-vidhya.ipynb), move it to an old_version/ folder and mention that it contains the problems listed in section 5.

## 8. Future improvements
Tune the LightGBM settings with GridSearchCV or Optuna.
Add more history features, such as the average purchase of each user within each product category.
Try XGBoost or CatBoost and blend the models.
Add the official competition metric if it is not RMSE.
## 9. Tech stack

Python, pandas, NumPy, scikit-learn, LightGBM, Matplotlib, Seaborn, Jupyter Notebook.
