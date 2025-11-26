# Script direcionado para fazer gráficos da análise exploratória e alguns
# gráficos adicionais sobre os erros de alguns modelos. Neste script nenhum
# modelo é ajustado.

# packages
library(keras3)
library(ggplot2)

# config
set.seed(236153)
theme_set(theme_bw())

# baixando e lendo dados
mnist <- dataset_mnist()
x_train <- mnist$train$x
y_train <- mnist$train$y
x_test <- mnist$test$x/255
y_test <- mnist$test$y
rm(mnist)  # liberando memória

# transforma matriz 28x28 em vetor 1x784 (flatten)
x_train_flat <- array_reshape(x_train, c(nrow(x_train), 784))


# Análise Exploratória ----------------------------------------------------
# Figura: exemplo de um único dígito (0)
pdf('plots/outros/amostra_0.pdf', width=5, height=5)
op <- par(mar=rep(0,4))
image(t(x_train[2,28:1,]), axes=F, col=gray((255:0)/255))  # 0
par(op)
dev.off()

# Figura: vários dígitos
digitos_i <- sapply(0:9, \(x) sample(which(y_train == x), 6))
pdf('plots/outros/amostra_grande.pdf', width=9, height=5.4)
op <- par(mfcol=c(6,10), mar=c(.5,.1,.5,.1))
for (i in digitos_i) {
  im <- t(x_train[i,28:1,])
  image(im, col=gray((255:0)/255), axes=F, useRaster=T)
}
par(op)
dev.off()

# Figura: dígito médio do treino
pdf('plots/outros/ditigo_medio.pdf', width=5, height=5)
op <- par(mar=rep(0,4))
matrix(apply(x_train_flat, 2, mean), 28, 28, byrow = T)[28:1,] |>
  t() |>
  image(col=gray((255:0)/255), axes=F, useRaster=T)
par(op)
dev.off()

# PCA ======================
pca <- prcomp(x_train_flat)
R2 <- pca$sdev^2 / sum(pca$sdev^2)
db_plot <- data.frame(R2, i=seq_along(R2), cumsum=cumsum(R2))

# Figura: variabilidade representada até 180 componentes
db_plot[1:180,] |> 
  ggplot(aes(x = i, y = R2)) +
  geom_line() +
  geom_point() +
  labs(x = 'Ordem da Componente', y='Proporção Representada da Variância') +
  theme(text = element_text(size = 13))

ggsave('plots/outros/pca_var.pdf', width = 9, height = 5.4)

# plot(R2[1:180], type='b', pch=16, xlab='Ordem da Componente',
#      main='Scree plot', ylab='Proproção Acumulada da Variância Explicada',
#      xlim=c(0, 180))

# Figura: variabilidade acumulada até 180 componentes
db_plot[1:180,] |> 
  ggplot(aes(x = i, y = cumsum)) +
  geom_line() +
  geom_point() +
  labs(x = 'Ordem da Componente', y = 'Proporção Acumulada de Representação') +
  theme(text = element_text(size = 13))

ggsave('plots/outros/pca_var_acumulada.pdf', width = 9, height = 5.4)

# plot(cumsum(R2)[1:180], type='b', pch=16, xlab='Ordem da Componente',
#      main='Scree plot', ylab='Proproção Acumulada da Variância Explicada',
#      xlim=c(0, 180))


# Figura: plot 14 componentes
pdf('plots/outros/amostra_componentes.pdf', width=9, height=5.4)
op <- par(mfrow=c(2,7), omi=c(0,0,0,0)+0.1, mai=c(0,0,0,0)+0.05)
for (i in 1:14) {
  (matrix(pca$rotation[,i], 28, byrow=T)[28:1,]) |>
    t() |> 
    image(col=gray((255:0)/255), axes=F, useRaster=T)
}
par(op)
dev.off()


# ajuste do PCA com 44 componentes
# predict(pca)[,1:44] é equivalente a pca$x[,1:44]
pca_44 <- prcomp(x_train_flat, rank.=44)   # ajustando modelo com 44 componentes
pred <- pca_44$x[as.numeric(digitos_i),] %*% t(pca_44$rotation[,1:44])

# Figura: reconstrução dos dados usando as componentes
pdf('plots/outros/amostra_grande_pca.pdf', width=9, height=5.4)
op <- par(mfcol=c(6,10), mar=c(.5,.1,.5,.1))
for (i in 1:60) {
  matrix(pred[i,], 28, 28, byrow=T)[28:1,] |>
    t() |>
    image(col=gray((255:0)/255), axes=F, useRaster=T)
}
par(op)
dev.off()


#Erros e acertos de CNN ---------------------------------------------------

model_cnn <- load_model("models/best_model_cnn.keras") #modelo que teve melhor acurácia

# Predição
pred_probs <- model_cnn %>% predict(x_test)
# Converte probabilidade em classe
predicted_classes <- max.col(pred_probs) - 1

results <- data.frame(
  truth = factor(y_test),
  prediction = factor(predicted_classes)
)

# Figura: acertos na predição de dígitos
acertos_digitos_i <- sapply(levels(results$truth), function(x) {
  which(results$truth == x & results$prediction == x)[1]
})

# Abrir PDF
pdf("plots/outros/acertos_por_digito.pdf", width = 6, height = 8)

op <- par(mfrow = c(3,4), mar = c(2,0.5,2,0.5))

for (idx in acertos_digitos_i) {
  
  if (is.na(idx)) { 
    plot.new()
    mtext("Sem acertos", side = 1, line = .5)
    next
  }
  
  im <- t(x_test[idx, 28:1, ])
  image(im, col = gray((255:0)/255), axes = F, useRaster = T)
  
  # valores
  verdade <- as.character(results$truth[idx])
  pred    <- as.character(results$prediction[idx])
  
  # colocar texto
  mtext(paste("Dígito:", verdade, "| Pred:", pred),
        side = 1, line = 0.5, cex = 1)
}

par(op)
dev.off()

# Figura: erros na predição de dígitos
erros_digitos_i <- sapply(levels(results$truth), function(x) {
  which(results$truth == x & results$prediction != x)[1]
})

# Abrir PDF
pdf("plots/outros/erros_por_digito.pdf", width = 6, height = 8)

op <- par(mfrow = c(3,4), mar = c(2,0.5,2,0.5))

for (idx in erros_digitos_i) {
  
  if (is.na(idx)) { 
    plot.new()
    mtext("Sem erro", side = 1, line = .5)
    next
  }
  
  im <- t(x_test[idx, 28:1, ])
  image(im, col = gray((255:0)/255), axes = F, useRaster = T)
  
  # valores
  verdade <- as.character(results$truth[idx])
  pred    <- as.character(results$prediction[idx])
  
  # colocar texto
  mtext(paste("Dígito:", verdade, "| Pred:", pred),
        side = 1, line = 0.5, cex = 1)
}

par(op)
dev.off()
