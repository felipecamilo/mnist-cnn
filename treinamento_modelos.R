# código da atividade final da matéria de aprendizado ME906 - Métodos
# em Aprendizado Supervisionado Máquina, desenvolvida no 2º semestre de 2025.
# Banco de dados: MNIST

# packages
library(ggplot2)
library(keras3)
library(tidymodels)
library(ranger)
library(nnet)
library(xgboost)
library(rsample)
library(kableExtra)

# baixando e lendo dados
mnist <- dataset_mnist()

# processamento -----------------------------------------------------
# y representa a label (o numero correspondente a imagem)
y_train_all <- mnist$train$y
y_test <- mnist$test$y

#y_train_all[1] #a primeira imagem é o número 5

#NORMALIZAÇÃO
# x representa os pixels
x_train_all <- mnist$train$x/255 # normalizando valores de pixels para a unidade
x_test <- mnist$test$x/255  #normalizando valores de pixels para a unidade

#x_train_all[1,,] # é a primeira imagem do banco de dados (pixels)!

#REFORMATAÇÃO DA IMAGEM
x_train_all_flatten <- array_reshape(x_train_all, c(nrow(x_train_all), 784)) #tornando cada matriz 28x28 em um vetor 1x784 (flatten)
x_test_flatten <- array_reshape(x_test, c(nrow(x_test), 784)) #tornando cada matriz 28x28 em um vetor 1x784 (flatten)

#x_train_all_flatten[1,] # é a primeira imagem (pixels)!

#CODIFICAÇÃO ONE-HOT (feita nos y) - será usada no treinamento dos modelos
y_train_all_one_hot <- to_categorical(y_train_all, 10) #one hot encoding, codifica na ordem crescente de inteiros (0, 1, 2...10)
y_test_one_hot <- to_categorical(y_test, 10) #one hot encoding

# juntando as duas partes (x e y) transformando em tibble (nossos bancos de dados treino e teste) para usar o validation_split
train_all_dataframe <- as_tibble( data.frame(x_train_all_flatten,
                                             label = as.factor(y_train_all)) )
test_dataframe <- as_tibble( data.frame(x_test_flatten,
                                        label = as.factor(y_test)) )
#train_all_dataframe[1,] #é a primeira imagem do banco de treino (as colunas sao os pixels e a ultima coluna é o y)


#separando treino em treino e validação -----------------------------------------------------
set.seed(123)

val_split <- validation_split(train_all_dataframe, prop = 0.8, strata = label)

train_idx <- val_split$splits[[1]]$in_id #
val_idx   <- seq(1,nrow(train_all_dataframe))[-train_idx]


train_df <- train_all_dataframe[train_idx, ]   # dados do treino
val_df   <- train_all_dataframe[val_idx, ]     # dados da validacao


########### REMOVER DEPOIS!!!!!!!! ############################################
# dados provisorios para agilizar a execucao
# train_all_dataframe <- train_all_dataframe %>% sample_n(1000)
# test_dataframe <- test_dataframe %>% sample_n(1000)
#
# val_split <- validation_split(train_all_dataframe, prop = 0.8, strata = label)
#
# train_idx <- val_split$splits[[1]]$in_id #
# val_idx   <- seq(1,nrow(train_all_dataframe))[-train_idx]
#
# train_df <- train_all_dataframe[train_idx, ]   # dados do treino
# val_df   <- train_all_dataframe[val_idx, ]     # dados da validacao
##############################################################################


# Regressão Logística -----------------------------------------------------
cat('Iniciando treinamento (Reg Logística):', format(Sys.time(), "%H:%M %d/%m"), '\n')
##receita
logr_rec <- recipe(label ~ ., data = train_all_dataframe)

## especificações
logr_spec <- multinom_reg() %>%
  set_mode("classification") %>%
  set_engine("nnet", trace = FALSE, MaxNWts = 10000)

## workflow
logr_wf <- workflow() %>%
  add_recipe(logr_rec) %>%
  add_model(logr_spec)

## ajuste com os dados de treino (1000 obs ~ 43 segundos)
logr_fit <- fit(
  logr_wf,
  data = train_df
)

## avaliação no conjunto de validação
logr_pred_val <- predict(logr_fit, new_data = val_df) %>% bind_cols(val_df %>% select(label))

## Checar métricas na validação
logr_aug_val <- augment(logr_fit, new_data = val_df)
logr_val_accuracy <- logr_aug_val %>%
  metrics(truth = label, estimate = .pred_class)
acuracia_logr <- logr_val_accuracy %>%
  filter(.metric == "accuracy") %>%
  pull(.estimate)

## Matriz de confusão
# logr_fit %>%
#   augment(new_data = val_df) %>%
#   conf_mat(truth = label, estimate = .pred_class) %>%
#   autoplot(type = "heatmap")

cat('Finalizando treinamento (Reg Logística):', format(Sys.time(), "%H:%M %d/%m"), '\n')


# ## treino com validação
# logr_res <- fit_resamples(
#   logr_wf,
#   resamples = val_split
# )
#
# # Checar métricas médias na validação
# logr_val_accuracy <- collect_metrics(logr_res)$mean[1]



# Regressão Logística com PCA ---------------------------------------------
cat('Iniciando treinamento (Reg Logística com PCA):',
    format(Sys.time(), "%H:%M %d/%m"), '\n')

##receita
pca_logr_rec <- recipe(label ~ ., data = train_all_dataframe) %>%
  step_pca(all_predictors(), num_comp = tune())

## especificações
pca_logr_spec <- multinom_reg() %>%
  set_mode("classification") %>%
  set_engine("nnet", trace = FALSE, MaxNWts = 10000)

## workflow
pca_logr_tune_wf <- workflow() %>%
  add_recipe(pca_logr_rec) %>%
  add_model(pca_logr_spec)

# hiperparâmetros
pca_logr_grid <- grid_regular(
  num_comp( range = c(1, 100) ),
  levels = 10
)

## ajustando modelos (1000 obs ~ 11 segundos)
pca_logr_fit_grid <- tune_grid(
  pca_logr_tune_wf,
  train_df,
  grid = pca_logr_grid,
  resamples = val_split
)

## selecionando melhor modelo com base no rmse
best_pca_logr <- select_best(pca_logr_fit_grid, metric = 'accuracy')

best_pca_logr_val_accuracy <- show_best(pca_logr_fit_grid, metric = "accuracy", n = 1)$mean #pega o valor da melhor acurácia

## plot de tunning
tunning_plot_pca_logr <- pca_logr_fit_grid |>
  collect_metrics(type = 'wide') |>
  ggplot(aes(x = num_comp, y = accuracy)) +
  geom_point(color = "#4281b4") +
  geom_line(color = "#4281b4") +
  theme_bw()
# tunning_plot_pca_logr

ggsave("plots/reg_log/com_pca/tunning_plot.pdf", plot = tunning_plot_pca_logr)

cat('Finalizando treinamento (Reg Logística com PCA):',
    format(Sys.time(), "%H:%M %d/%m"), '\n')



# Random Forest -----------------------------------------------------------
cat('Iniciando treinamento (RF):',
    format(Sys.time(), "%H:%M %d/%m"), '\n')
## receita
rf_rec <- recipe(label ~ ., data = train_all_dataframe )

## especificações
rf_tune_spec <- rand_forest(
  mtry = tune(),
  trees = tune(),
  min_n = tune()) %>%
  set_mode('classification') %>%
  set_engine('ranger', importance = 'impurity')  # default

## workflow
rf_tune_wf <- workflow() %>%
  add_recipe(rf_rec) %>%
  add_model(rf_tune_spec)

## definindo grid
rf_grid <- grid_regular(  # espécie de expand.grid
  mtry( range = c(2, round( sqrt(ncol(train_all_dataframe)) )) ),
  trees(range = c(100, 500)),
  min_n(range = c(2, 20)),
  levels = 3
)

# Paralelização opcional
# library(doParallel)
# cl <- makeCluster(parallel::detectCores() - 1)
# cl <- makeCluster(6)
# registerDoParallel(cl)

## ajustando modelos (1000 obs ~ 31 segundos)
rf_fit_grid <- tune_grid(
  rf_tune_wf,
  resamples = val_split,
  grid = rf_grid
)
# stopCluster(cl)

## selecionando melhor modelo com base no rmse
best_rf <- select_best(rf_fit_grid, metric = 'accuracy')

best_rf_val_accuracy <- show_best(rf_fit_grid, metric = "accuracy", n = 1)$mean

## plot de tunning
tunning_plot_rf <- rf_fit_grid |>
  collect_metrics(type = 'wide') |>
  ggplot(aes(x = mtry, y = accuracy, col = as.factor(trees))) +
  geom_point() +
  geom_line() +
  facet_grid(~ min_n,
             labeller = labeller(min_n = \(x) paste('min_n:', x))) +
  labs(col='trees')+
  theme_bw()+
  theme(
    strip.text = element_text(face = "bold", size = 12),
    strip.background = element_rect(fill = "white", color = "black") # <- muda fundo do facet
  )
# tunning_plot_rf

ggsave("plots/random_forest/tunning_plot.pdf", plot = tunning_plot_rf)

cat('Finalizando treinamento (RF):',
    format(Sys.time(), "%H:%M %d/%m"), '\n')



# REDE NEURAL MULTICAMADA (multi layer perceptron) ------------------------
load('teste.RData')

cat('Iniciando treinamento (Rede Neural 1):',
    format(Sys.time(), "%H:%M %d/%m"), '\n')

## separando validação:

x_train_flatten <- x_train_all_flatten[train_idx,] #indices das imagens de treino e extraindo as preditoras (formato 784)
y_train_one_hot <- y_train_all_one_hot[train_idx,] #indices das imagens de treino e extraindo as labels das imagens (exemplo: o 3 é 0001000000)

x_validation_flatten <- x_train_all_flatten[val_idx,] #mesma coisa para os dados de validacao
y_validation_one_hot <- y_train_all_one_hot[val_idx,]

## configurando rede multicamada -MLP
model_mlp <- keras_model_sequential()
model_mlp %>%
  layer_dense(units = 256, activation = "relu", input_shape = c(784)) %>% #primeira hidden layer 256 neurons, funcao ativacao relu
  layer_dropout(rate = 0.4) %>% #regularização
  layer_dense(units = 128, activation = "relu") %>% #segunda hidden layer 128 neurons, relu
  layer_dropout(rate = 0.3) %>% #regularização
  layer_dense(units = 64, activation = "relu") %>% #terceira hidden layer 64 neurons, relu
  layer_dropout(rate = 0.3) %>% #regularização 
  layer_dense(units = 128, activation = "relu") %>% #quarta hidden layer 128 neurons, funcao ativacao relu
  layer_dropout(rate = 0.3) %>% #regularização
  layer_dense(units = 10, activation = "softmax") #layer de saída

# summary(model_mlp)

## fitando rede multicamada

callback_best_mlp <- callback_model_checkpoint(
  filepath = "models/best_model_mlp.keras",
  monitor = "val_accuracy",
  save_best_only = TRUE,
  mode = "max",
  verbose = 1
)

model_mlp %>% compile(loss = "categorical_crossentropy", #definindo func de perda, otimizador, rastreamos a acurácia ao longo das epocas
                    optimizer = optimizer_rmsprop(),
                    metrics = c("accuracy"))

history_mlp <- model_mlp %>%
  fit(x_train_flatten, y_train_one_hot, epochs = 30, batch_size = 128, #dados, quantidade de epocas e tamanho do batch
      validation_data = list(x_validation_flatten, y_validation_one_hot),
      callbacks = callback_best_mlp) #dados de validação para acompanhar métricas

mlp_val_accuracy <- max(history_mlp$metrics$val_accuracy) # pega a melhor acurácia que o modelo atingiu nos dados de validacao

model_mlp <- load_model("models/best_model_mlp.keras") #modelo que teve melhor acurácia

## plot do histórico mlp
df_hist_mlp <- as.data.frame(history_mlp)

df_hist_mlp <- df_hist_mlp %>% mutate( metric = ifelse(metric == "loss", "perda", "acurácia"),
                              data = ifelse(data == "training", "treino", "validação") )

plot_hist_mlp <- ggplot(df_hist_mlp,
       aes(x = epoch, y = value, color = data)) +
  geom_line(size = 1) +
  geom_point(size = 2) +
  facet_wrap(~metric, scales = "free_y", ncol = 1) +
  scale_color_manual(values = c("treino" = "#4281b4", "validação" = "#62b36e")) +
  theme_bw() +
  labs(x = "Época", y = NULL, color = NULL) +
  theme(
    legend.position = "bottom",
    strip.text = element_text(face = "bold", size = 12),
    strip.background = element_rect(fill = "white", color = "black"), # <- muda fundo do facet
    panel.grid.minor = element_blank()
  )

ggsave("plots/mlp/hist_plot.pdf", plot_hist_mlp)


cat('Finalizando treinamento (Rede Neural 1):',
    format(Sys.time(), "%H:%M %d/%m"), '\n')



# REDE NEURAL CONVOLUCIONAL (convolutional neural network) ----------------
cat('Iniciando treinamento (Rede Neural 2):',
    format(Sys.time(), "%H:%M %d/%m"), '\n')

## separação treino e teste
x_train_all <- array_reshape(x_train_all, c(nrow(x_train_all), 28, 28, 1))
x_test <- array_reshape(x_test, c(nrow(x_test), 28, 28, 1))

## separação treino em treino e validacao
x_train <- x_train_all[train_idx, , , ,drop = FALSE]#drop false impede de retirar a ultima dimensão de canal (cinza)
x_validation <- x_train_all[val_idx, , , ,drop = FALSE]

y_train_one_hot <- y_train_all_one_hot[train_idx,] #indices das imagens de treino e extraindo as labels das imagens (exemplo: o 3 é 0001000000)
y_validation_one_hot <- y_train_all_one_hot[val_idx,]


## configura rede neural convolucional

model_cnn <- keras_model_sequential() %>%
  layer_conv_2d(filters = 32, kernel_size = c(3, 3), #criando 32 filtros de convolução, a partir de matrizes de convolução 3x3
                padding = "same", activation = "relu", # fazendo padding = same (criando borda) pra não mudar dimensão da imagem
                input_shape = c(28, 28, 1)) %>%
  layer_max_pooling_2d(pool_size = c(2, 2)) %>% #pooling reduz a dimensão da imagem, cortando a imagem em blocos 2x2 (nesse caso) e pegando o pixel maximo
  layer_conv_2d(filters = 64, kernel_size = c(3, 3), #criando 64 filtros a partir dos 32 anteriores, com matriz de convolucao 3x3
                padding = "same", activation = "relu") %>%# padding = same dnv
  layer_max_pooling_2d(pool_size = c(2, 2)) %>% #pooling 2x2 dnv
  layer_conv_2d(filters = 128, kernel_size = c(3, 3), #outra convolucao
                padding = "same", activation = "relu") %>%
  layer_max_pooling_2d(pool_size = c(2, 2)) %>% #diminui dimensão com pooling dnv
  layer_conv_2d(filters = 256, kernel_size = c(3, 3), # mais convolução
                padding = "same", activation = "relu") %>%
  layer_flatten() %>% #transformando os resultados em um único vetor
  layer_dropout(rate = 0.5) %>% #regularização apagando pesos(coeficientes) da camada flatten
  layer_dense(units = 256, activation = "relu") %>% 
  layer_dropout(rate = 0.4) %>% 
  layer_dense(units = 128, activation = "relu") %>% 
  layer_dropout(rate = 0.3) %>% 
  layer_dense(units = 64, activation = "relu") %>% 
  layer_dropout(rate = 0.3) %>% 
  layer_dense(units = 128, activation = "relu") %>% 
  layer_dropout(rate = 0.3) %>% 
  layer_dense(units = 10, activation = "softmax") 

# summary(model_cnn)# resumo da arquitetura da rede

## fitando CNN
model_cnn %>% compile(loss = "categorical_crossentropy", #mesma loss para classificação
                  optimizer = optimizer_rmsprop(), metrics = c("accuracy")) #rastreando a métrica acurácia ao longo das épocas

callback_best_cnn <- callback_model_checkpoint(
  filepath = "models/best_model_cnn.keras", #filepath = "models/best_model_cnn.hdf5"
  monitor = "val_accuracy",
  save_best_only = TRUE,
  mode = "max",
  verbose = 1
) #filepath = "models/best_model_cnn.hdf5"

history_cnn <- model_cnn %>% fit(x_train, y_train_one_hot, epochs = 30,
                         batch_size = 128, validation_data = list(x_validation, y_validation_one_hot),
                         callbacks = callback_best_cnn)

cnn_val_accuracy <- max(history_cnn$metrics$val_accuracy)
cnn_val_accuracy

## plot do histórico
df_hist_cnn <- as.data.frame(history_cnn)

df_hist_cnn <- df_hist_cnn %>% mutate( metric = ifelse(metric == "loss", "perda", "acurácia"),
                                       data = ifelse(data == "training", "treino","validação") )

plot_hist_cnn <- ggplot(df_hist_cnn,
                        aes(x = epoch, y = value, color = data)) +
  geom_line(size = 1) +
  geom_point(size = 2) +
  facet_wrap(~metric, scales = "free_y", ncol = 1) +
  scale_color_manual(values = c("treino" = "#4281b4", "validação" = "#62b36e")) +
  theme_bw() +
  labs(x = "Época", y = NULL, color = NULL) +
  theme(
    legend.position = "bottom",
    strip.text = element_text(face = "bold", size = 12),
    strip.background = element_rect(fill = "white", color = "black"), # <- muda fundo do facet
    panel.grid.minor = element_blank()
  )

ggsave("plots/cnn/hist_plot.pdf", plot_hist_cnn)

##predição no teste
# model_cnn <- load_model_hdf5("models/best_model_cnn.hdf5") #modelo que teve melhor acurácia
model_cnn <- load_model("models/best_model_cnn.keras") #modelo que teve melhor acurácia

## acurácia no teste: 
# accuracy <- function(pred, truth){
#  return(mean(drop(as.numeric(pred)) == drop(truth)))
# }
# predicted_classes <- as.numeric(model_cnn %>% predict(x_test) %>% k_argmax())
# 
# cnn_test_accurracy <- accuracy(predicted_classes,y_test)

## acurácia no teste: 
# Predição
pred_probs <- model_cnn %>% predict(x_test)
# Converte probabilidade em classe
predicted_classes <- max.col(pred_probs) - 1
# Acurácia
cnn_test_accurracy <- mean(predicted_classes == y_test)
cat("Acurácia no teste:", cnn_test_accurracy, "\n")


## matriz de confusão no teste
results <- tibble(
  truth = factor(y_test),
  prediction = factor(predicted_classes)
)

confusion_matrix <- as_tibble(as.data.frame( conf_mat(results, truth = truth, estimate = prediction)$table ))
confusion_matrix

# confusion_matrix
cm <- ggplot(confusion_matrix, aes(x = Prediction, y = Truth, fill = Freq)) +
  geom_tile(color = "white") +
  geom_text(aes(label = Freq), color = "black", size = 3) +
  scale_fill_gradient(low = "#f0f0f0", high = "#4281b4") +
  scale_y_discrete(limits = rev(levels(confusion_matrix$Prediction))) + 
  coord_equal() +
  labs(
    title = "Matriz de Confusão - MNIST",
    x = "Classe Prevista",
    y = "Classe Verdadeira",
    fill = "Contagem"
  ) +
  theme_minimal()

ggsave("plots/cnn/test_cm_cnn.pdf",cm)



# COMPARACAO DE MODELOS ----------------
#tabela de comparação de modelos
tabela_comparacao <- data.frame(
  Modelo = c("Regressão Logística",
             "PCA + Regressão logística", 
             "Floresta Aleatória",
             "MLP",
             "CNN"),
  `Acurácia de Validação` = c(logr_val_accuracy$.estimate[[1]], 
                              best_pca_logr_val_accuracy,
                              best_rf_val_accuracy, 
                              mlp_val_accuracy, 
                              cnn_val_accuracy))

# tabela_comparacao <- table(tabela_comparacao)

saveRDS(tabela_comparacao, "tabels/tabela_comparacao.rds")

#tabela de resultado da cnn no teste
tabela_cnn_teste <- data.frame( Modelo = c("CNN"), `Acurácia de Teste` = c(cnn_test_accurracy) )

tabela_cnn_teste <- table(tabela_cnn_teste)

saveRDS(tabela_cnn_teste, "tabels/tabela_cnn_teste.rds")


cat('Finalizando treinamento (Rede Neural 2):',
    format(Sys.time(), "%H:%M %d/%m"), '\n')


