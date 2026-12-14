# install.packages("tidyverse")
library(tidyverse)
# install.packages("broom")
library(broom)
# install.packages("nortest")
library(nortest)
# install.packages("car")
library(car)
# install.packages("rsm")
library(rsm)

#Load raw xgboost model data
xgb_data <- read_csv("modeloutputs.csv")
summary(xgb_data)

#Transform and standardize the predictor variables
std_data <- xgb_data %>%
    mutate(
        log_lr_z = as.vector(scale(log10(learning_rate))),
        depth_z  = as.vector(scale(max_depth))
    )
summary(std_data)

#Create response surface methodology model
rsm_fit <- rsm(f1 ~ SO(depth_z, log_lr_z), data = std_data)
summary(rsm_fit)

aug_rsm <- augment(rsm_fit, data = std_data)

#Check for equal variance assumption
ggplot(aug_rsm, aes(x = .fitted, y = .resid)) +
    geom_point(color = "#21918C", alpha = 0.6) +
    geom_hline(yintercept = 0, linetype = "dashed", color = "#440154") +
    theme_bw() +
    labs(title = "Residuals vs Fitted", x = "Fitted Values", y = "Residuals")
ggsave("rsm_equal_variance.png", width = 7, height = 5, dpi = 300)

#Q-Q plot to check for normal residuals assumption
ggplot(aug_rsm, aes(sample = .resid)) +
    stat_qq(color = "#21918C", alpha = 0.6) +
    stat_qq_line(color = "#440154", linewidth = 1) +
    theme_bw() +
    labs(
        title = "Normal Q-Q Plot",
        x = "Theoretical Quantiles",
        y = "Sample Quantiles"
    )
ggsave("rsm_normal_residuals.png", width = 7, height = 5, dpi = 300)

#Check VIF to make sure there's no multicollinearity issue
print(vif(rsm_fit))

#Anderson-Darling test for normal residuals
ad.test(resid(rsm_fit))

#Untransform optimal z-scores back to original hyperparameter units
opt_z <- canonical(rsm_fit)$xs
opt_depth <- opt_z["depth_z"] * sd(xgb_data$max_depth) + mean(xgb_data$max_depth)
opt_lr <- 10^(opt_z["log_lr_z"] * sd(log10(xgb_data$learning_rate)) + mean(log10(xgb_data$learning_rate)))

#Print the optimal XGBoost model settings
cat(sprintf("Optimal max_depth: %.1f\nOptimal learning_rate: %.5f\n",
    opt_depth, opt_lr))

#Build grid in original units for contour plotting
grid_natural <- expand.grid(
    max_depth = seq(min(xgb_data$max_depth), max(xgb_data$max_depth), length.out = 100),
    learning_rate = seq(min(xgb_data$learning_rate), max(xgb_data$learning_rate), length.out = 100)
) %>%
    mutate(
        depth_z = (max_depth - mean(xgb_data$max_depth)) / sd(xgb_data$max_depth),
        log_lr_z = (log10(learning_rate) - mean(log10(xgb_data$learning_rate))) / sd(log10(xgb_data$learning_rate))
    )

grid_natural$pred_f1 <- as.numeric(predict(rsm_fit, newdata = grid_natural))

#Plot contour of max_depth and learning_rate vs predicted F1 score
ggplot(grid_natural, aes(x = max_depth, y = learning_rate, z = pred_f1)) +
    geom_contour_filled(bins = 12) +
    geom_contour(color = "white", alpha = 0.45, linewidth = 0.4, bins = 12) +
    geom_point(
        data = xgb_data,
        aes(x = max_depth, y = learning_rate),
        inherit.aes = FALSE,
        color = "black", fill = "white", shape = 21, size = 2.2
    ) +
    scale_x_continuous(breaks = sort(unique(xgb_data$max_depth))) +
    scale_y_continuous(breaks = sort(unique(xgb_data$learning_rate))) +
    scale_fill_viridis_d(option = "viridis", name = "Predicted F1") +
    theme_bw(base_size = 12) +
    labs(
        title = "XGBoost Response Surface: Predicted F1 Score",
        x = "max_depth",
        y = "learning_rate"
    )
ggsave("rsm_contour.png", width = 7, height = 5, dpi = 300)
