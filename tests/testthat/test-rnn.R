# create training numbers
X1 = sample(0:127, 7000, replace=TRUE)
X2 = sample(0:127, 7000, replace=TRUE)

# create training response numbers
Y <- X1 + X2

# function int2bin and bin2int
int2bin <- function(integer, length=8) {
  t(sapply(integer, i2b, length=length))
}

i2b <- function(integer, length=8){
  rev(as.numeric(intToBits(integer))[1:length])
}

bin2int <- function(binary){
  # round
  binary <- round(binary)
  # determine length of binary representation
  length <- dim(binary)[2]
  # apply to full matrix
  apply(binary, 1, b2i)
}

b2i <- function(binary)
  packBits(as.raw(rev(c(rep(0, 32-length(binary) ), binary))), 'integer')

# convert to binary
X1 <- int2bin(X1)
X2 <- int2bin(X2)
Y  <- int2bin(Y)

# Create 3d array: dim 1: samples; dim 2: time; dim 3: variables.
X <- array( c(X1,X2), dim=c(dim(X1),2) )
Y <- array( Y, dim=c(dim(Y),1) ) 

# train the model
model <- trainr(Y=Y[,dim(Y)[2]:1,,drop=F],
                X=X[,dim(X)[2]:1,,drop=F],
                learningrate   =  0.1,
                hidden_dim     =  c(10,10),
                numepochs      =  5,
                batch_size     = 100,
                momentum       =0,
                use_bias       = F,
                learningrate_decay = 1)

# create test inputs
A1 = int2bin( sample(0:127, 7000, replace=TRUE) )
A2 = int2bin( sample(0:127, 7000, replace=TRUE) )

# create 3d array: dim 1: samples; dim 2: time; dim 3: variables
A <- array( c(A1,A2), dim=c(dim(A1),2) )

# predict
B  <- predictr(model, A[,dim(A)[2]:1,,drop=F])[,dim(A)[2]:1]

# inspect the differences              
# expect_equal(sum(bin2int(B)), 888626)
# print(sum(bin2int(B)))
# print(sum(bin2int(A1))+sum(bin2int(A2)))

test_that("GRU backpropagation matches numerical gradients", {
  check_gru_gradients <- function(input_dim, hidden_dim, output_dim, time_dim, use_bias, eps = 1e-6) {
    set.seed(123)
    X <- array(runif(1 * time_dim * input_dim, -1, 1), dim = c(1, time_dim, input_dim))
    Y <- array(runif(1 * time_dim * output_dim, 0, 1), dim = c(1, time_dim, output_dim))

    model <- list(
      input_dim = input_dim,
      hidden_dim = hidden_dim,
      output_dim = output_dim,
      synapse_dim = c(input_dim, hidden_dim, output_dim),
      time_dim = time_dim,
      sigmoid = "logistic",
      network_type = "gru",
      numepochs = 1,
      batch_size = 1,
      learningrate = 0.1,
      learningrate_decay = 1,
      momentum = 0,
      update_rule = "sgd",
      use_bias = use_bias,
      seq_to_seq_unsync = FALSE,
      last_layer_error = Y * 0,
      last_layer_delta = Y * 0,
      current_epoch = 1
    )
    model <- rnn:::init_r(model)
    model$error <- array(0, dim = c(1, 1))

    store <- predictr(model, X, hidden = TRUE, real_output = FALSE)
    for (i in seq(length(model$hidden_dim))) {
      model$store[[i]][1,,,] <- store[[i]]
    }
    model$store[[length(model$hidden_dim) + 1]][1,,] <- store[[length(model$hidden_dim) + 1]]

    model_bp <- rnn:::backprop_r(model, X, Y, 1)

    loss_fn <- function(m) {
      pred <- predictr(m, X, hidden = FALSE, real_output = FALSE)
      0.5 * sum((Y - pred)^2)
    }

    expect_grad_close <- function(analytical, getter, setter) {
      num <- analytical * 0
      for (idx in seq_along(analytical)) {
        v_plus <- getter(model)
        v_plus[idx] <- v_plus[idx] + eps
        v_minus <- getter(model)
        v_minus[idx] <- v_minus[idx] - eps
        num[idx] <- -(loss_fn(setter(model, v_plus)) - loss_fn(setter(model, v_minus))) / (2 * eps)
      }
      expect_equal(analytical, num, tolerance = 1e-6)
    }

    for (i in seq_along(model$time_synapse)) {
      expect_grad_close(
        model_bp$time_synapse_update[[i]],
        function(m) m$time_synapse[[i]],
        function(m, v) { m$time_synapse[[i]] <- v; m }
      )
    }
    for (i in seq_along(model$recurrent_synapse)) {
      expect_grad_close(
        model_bp$recurrent_synapse_update[[i]],
        function(m) m$recurrent_synapse[[i]],
        function(m, v) { m$recurrent_synapse[[i]] <- v; m }
      )
    }
    if (use_bias) {
      for (i in seq_along(model$bias_synapse)) {
        expect_grad_close(
          model_bp$bias_synapse_update[[i]],
          function(m) m$bias_synapse[[i]],
          function(m, v) { m$bias_synapse[[i]] <- v; m }
        )
      }
    }
  }

  check_gru_gradients(input_dim = 2, hidden_dim = c(3), output_dim = 1, time_dim = 4, use_bias = TRUE)
  check_gru_gradients(input_dim = 1, hidden_dim = c(1), output_dim = 1, time_dim = 3, use_bias = FALSE)
  check_gru_gradients(input_dim = 2, hidden_dim = c(3, 3), output_dim = 2, time_dim = 3, use_bias = TRUE)
})

test_that("GRU training reduces error over epochs", {
  set.seed(123)
  X <- array(runif(10 * 4 * 2, -1, 1), dim = c(10, 4, 2))
  Y <- array(0.2 + 0.6 * (X[,,1] > 0), dim = c(10, 4, 1))
  model <- trainr(
    Y = Y,
    X = X,
    learningrate = 0.5,
    hidden_dim = c(4),
    network_type = "gru",
    numepochs = 20,
    use_bias = TRUE,
    epoch_function = c(epoch_annealing)
  )
  errors <- attr(model, "error")
  expect_lt(errors[length(errors)], errors[1])
})
