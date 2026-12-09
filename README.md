# Sample of eXplainableAI with SHAP

SHAP (SHapley Additive exPlanations) is a package to explain how each feature/variable influences results when a model makes prediction. It's based on the Shapley value of Game Theory and shows the process that each feature's contribution is added cumulatively to the base value (average predicted value) to arrive at the final expected value.

A _chest cancer prediction dataset_, the _matplotlib_ package provides, is used to understand SHAP and xAI and it is a binary classification task. It consists of textual and numeric variables without imaging data.

SHAP is applied to the "test/evaluation" step like the below:

```python
explainer = shap.TreeExplainer(model)
shap_values = explainer(X_test)
```

The code creates three images in the end to describe "which features matter most overall?" (bar graph, beeswarm) and "why did the model decide this for each patient?" (waterfall)

Other two graph look intuitive and you can understand easily unlike waterfall graph, because the waterfall graph has _f(x)_ and _E[f(X)]_ corresponding to the final expected value and the average predicted value.

As you can see the "Explanation for test patient # 0" image, there are _f(x)_ at the top and _E[f(X)]_ at the bottom. 0.625 of the average predicted value acts as the base value, which is the model's average prediction across the whole training data. It means "without knowing anything about a specific patient, the model would predict, on average, a 62.5% change of the tumor being benign."

## How TreeExplainer Computes it

```python
shap.TreeExplainer(model)
```

is called without passing any data. In that case, SHAP gets the average from the trees themselves.

### 1. Each tree's root node stores a class proportion.

Then a decision tree is trained, the top node holds all of its training samples, and it records what fraction of them are benign. A Random Forest trains each tree on a bootstrap sample, a random resample of the training data, so each root value is slightly differed:
_Tree1: 0.682, Tree2: 0.633 ..._

### 2. SHAP averages these root values across all 200 trees

The forest's prediction is the average of its trees, so its expected prediction is the average of their roots. Since 0.625 is gained through the Random Forest itself, it's a fixed value in this task. The SHAP values then describe how each feature moves the prediction away from that starting point(0.625)

You can notice the difference between two waterfall graphs below, which correspond to patient#0 and patient#5 in the test datasets. At the top of the graphs, -0 and 0.985 are displayed. Each of them are calculated as the proportion of 200 trees that predict a patient tumor to be benign. _(∵ n_estimators is set at 200 in RandomForestClassifier)_

The graphs show visually how much each feature contributes to producing the final expected values from the average predicted value (0.625). Patient#0 is classified as malignant(0) while patient#5 is classified as benign(1) in the end.



![shap_waterfall_patient0.png](xAI/shap_waterfall_patient0.png)

![shap_waterfall_patient5.png](xAI/shap_waterfall_patient5.png)
