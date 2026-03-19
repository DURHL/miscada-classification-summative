

#  setup and data loading

# set seed immediately so results don't change every time 
set.seed(123)




# make sure all the packages are installed so it doesn't break on the marker's pc
required_packages<-c("caret", "dplyr", "ggplot2", "ranger", "e1071")
new_packages <- required_packages[!(required_packages %in% installed.packages()[,"Package"])]
if(length(new_packages)) install.packages(new_packages)


# load them up
library(caret)
library(dplyr)
library(ggplot2)



# fetching directly from uci web to avoid local file path issues 
url<-"https://archive.ics.uci.edu/ml/machine-learning-databases/00468/online_shoppers_intention.csv"
shoppers_data <- read.csv(url, stringsAsFactors=TRUE)


# random forest 
shoppers_data$Revenue <- as.factor(ifelse(shoppers_data$Revenue == TRUE, "Buy", "NoBuy"))




# exploratory data analysis (eda



# check for missing data 
cat("total missing values in dataset:", sum(is.na(shoppers_data)), "\n")

#  look at the class imbalance 
print("class distribution:")
print(table(shoppers_data$Revenue))






#  plot to show the difference in page values between buyers and non-buyers

eda_plot <- ggplot(shoppers_data, aes(x=Revenue, y=PageValues, fill=Revenue)) +
  geom_boxplot(alpha=0.7, outlier.colour="red", outlier.alpha=0.3) +
  theme_minimal() +
  labs(title="page values vs purchasing intention",
       x="purchased? (revenue)",
       y="page values score") +
  scale_fill_manual(values=c("NoBuy"="#ff9999", "Buy"="#99ccff")) +
  theme(legend.position="none")

print(eda_plot)






#  data splitting & cross-validation



# need to split 80/20 ,  using caret's partition to keep the same % of buyers in both
set.seed(42) 
train_index<-createDataPartition(shoppers_data$Revenue, p=0.8, list=FALSE)

train_data <- shoppers_data[train_index, ]

test_data  <- shoppers_data[-train_index, ]



# setting up 5-fold cross validation. 
# using twoclasssummary to optimize for ROC instead of just raw accuracy
cv_control <- trainControl(method="cv", 
                           number=5,
                           classProbs=TRUE, 
                           summaryFunction=twoClassSummary)



# creating a second control object that automatically downsamples the majority class


cv_control_balanced <- trainControl(method="cv", 
                                    number=5,
                                    classProbs=TRUE, 
                                    summaryFunction=twoClassSummary,
                                    sampling="down")





# baseline model (logistic regression


print("running baseline logistic regression...")

# fitting a simple glm first just to see what the baseline sensitivity is
# ignoring the 0/1 probability warning
set.seed(42)
baseline_model<-train(Revenue~., 
                      data=train_data, 
                      method="glm", 
                      family="binomial",
                      trControl=cv_control,
                      metric="ROC")




#  advanced models (random forest standard vs balanced

print("running standard random forest...")


# setting up a tuning grid  trying a few different mtry values
# bagging helps reduce the variance of a single tree

rf_grid<-expand.grid(mtry=c(2, 4, 6),
                     splitrule="gini",
                     min.node.size=5)

set.seed(42)
rf_model_standard <- train(Revenue ~ ., 
                           data = train_data, 
                           method = "ranger",
                           trControl = cv_control,
                           tuneGrid = rf_grid,
                           importance = "impurity", 
                           metric = "ROC")



print("running balanced random forest (handling the class imbalance)...")


# training the exact same model but using the downsampled cross validation
set.seed(42)
rf_model_balanced <- train(Revenue ~ ., 
                           data=train_data, 
                           method="ranger",
                           trControl=cv_control_balanced,         # using the balanced one here!
                           tuneGrid=rf_grid,
                           importance="impurity", 
                           metric="ROC")



# compare all three models
print("comparing baseline vs standard rf vs balenced rf...")
results<-resamples(list(Logistic=baseline_model, 
                        RF_Standard=rf_model_standard, 
                        RF_Balanced=rf_model_balanced))
summary(results)







# 6. FEATURE IMPORTANCE & FINAL TEST SET EVALUATION 


# Evaluate final balanced model on 20% test set
print("evaluating final balanced model on 20% test set...")
final_predictions <- predict(rf_model_balanced, newdata=test_data)


# Create the confusion matrix
final_eval<-confusionMatrix(final_predictions, test_data$Revenue, positive="Buy")
print(final_eval)
