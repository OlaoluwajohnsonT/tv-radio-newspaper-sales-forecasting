# Marketing Mix Modelling (MMM) – Advertising & Sales

## Project Details

### Objectives
- Analyse the relationship between advertising spend (TV, Radio, Newspaper) and sales.  
- Compare machine learning models to evaluate predictive performance.  
- Quantify the contribution of each advertising channel.  
- Optimise budget allocation to maximise return on investment (ROI).  
- Provide a forecasting framework to simulate future ad strategies.  

### Dataset
- **Source**: Kaggle – *Advertising Budget and Sales Dataset*  
- **Variables**:  
  - `TV Ad Budget ($)`  
  - `Radio Ad Budget ($)`  
  - `Newspaper Ad Budget ($)`  
  - `Sales ($)`  

### Models Implemented
1. Multiple Linear Regression  
2. Ridge Regression  
3. Lasso Regression  
4. Decision Tree Regressor  
5. Random Forest Regressor  

### Key Findings
- **Random Forest** was the best-performing model (R² = 0.981, RMSE = 0.72).  
- **TV advertising** contributed ~64% to sales predictions, **Radio** ~35%, **Newspaper** <1%.  
- Linear models confirmed that Radio has the best marginal return per $100 spent. 

### Deliverables
- Jupyter Notebook with full analysis, modelling, and results.  
- Visualisations: scatterplots, heatmaps, feature importance charts.  
- Statistical summaries and model comparison table.  
- Final recommendations for **optimal marketing spend mix**.  
- Forecasting tool to test new budget strategies.

### ✅ Recommendations
- **Prioritise TV**: Allocate the majority of the budget to TV, as it is the dominant sales driver.  
- **Support with Radio**: Maintain strategic investment in Radio for cost-efficient sales uplift.  
- **Reduce Newspaper Spend**: Newspaper contributes little; reallocate this budget to TV and Radio.  
- **Adopt Data-Driven Forecasting**: Use the Random Forest forecasting tool to simulate scenarios before reallocating budgets.  
- **Continuous Optimisation**: Regularly update the model with new data to refine forecasts and adapt to market changes.  


---
