import mnist, strutils, math
import times # added for benchmarking

# Old Version - seq[seq[float]] matrices
proc matmulOld(X: seq[seq[float]], W: seq[seq[float]]): seq[seq[float]] =
  result = newSeq[seq[float]](X.len)
  
  for i in 0..<X.len:
    result[i] = newSeq[float](W[0].len)
  
  for i in 0..<X.len:
    for j in 0..<W[0].len:
      var sum = 0.0
      for k in 0..<X[0].len:
        sum += X[i][k] * W[k][j]
      result[i][j] = sum

# New Version - Matrix type
proc matmul(X: Matrix, W: Matrix): Matrix =
  result = newMatrix(X.rows, W.cols)
  
  for i in 0..<X.rows:
    for j in 0..<W.cols:
      var sum = 0.0
      for k in 0..<X.cols:
        sum += X[i,k] * W[k,j]
      result[i,j] = sum

proc transposeOld(X: seq[seq[float]]): seq[seq[float]] =
  result = newSeq[seq[float]](X[0].len)
  for j in 0..<X[0].len:
    result[j] = newSeq[float](X.len)
    for i in 0..<X.len:
      result[j][i] = X[i][j]

proc transpose(X: Matrix): Matrix =
  result = newMatrix(X.cols, X.rows)
  for i in 0..<X.rows:
    for j in 0..<X.cols:
      result[j,i] = X[i,j]

proc sigmoidOld(z: seq[seq[float]]): seq[seq[float]] =
  result = newSeq[seq[float]](z.len)
  for i in 0..<z.len:
    result[i] = newSeq[float](z[0].len)
    for j in 0..<z[0].len:
      result[i][j] = 1.0 / (1.0 + exp(-z[i][j]))

proc sigmoid(z: Matrix): Matrix =
  result = newMatrix(z.rows, z.cols)
  for i in 0..<z.rows:
    for j in 0..<z.cols:
      result[i,j] = 1.0 / (1.0 + exp(-z[i,j]))

proc forwardOld(X: seq[seq[float]], w: seq[seq[float]]): seq[seq[float]] =
  let weightedSum = matmul(X,w)
  return sigmoid(weightedSum)

proc forward(X: Matrix, w: Matrix): Matrix =
  let weightedSum = matmul(X,w)
  return sigmoid(weightedSum)

proc classifyOld(X: seq[seq[float]], w: seq[seq[float]]): seq[int] =
  let predictions = forward(X,w)
  result = newSeq[int](predictions.len)
  for i in 0..<predictions.len:
    var maxIndex = 0
    var maxVal = predictions[i][0]
    for j in 1..<predictions[i].len:
      if predictions[i][j] > maxVal:
        maxVal = predictions[i][j]
        maxIndex = j
    result[i] = maxIndex

proc classify(X: Matrix, w: Matrix): seq[int] =
  let predictions = forward(X,w)
  result = newSeq[int](predictions.len)
  for i in 0..<predictions.rows:
    var maxIndex = 0
    var maxVal = predictions[i,0]
    for j in 1..<predictions.cols:
      if predictions[i,j] > maxVal:
        maxVal = predictions[i,j]
        maxIndex = j
    result[i] = maxIndex

proc loss(X: seq[seq[float]], Y: seq[seq[float]], w: seq[seq[float]]): float =
  let yHat = forward(X,w)
  var sum = 0.0

  for i in 0..<Y.len:
    for j in 0..<Y[0].len:
      let firstTerm = Y[i][j] * ln(yHat[i][j] + 1e-15)
      let secondTerm = (1.0 - Y[i][j]) * ln(1.0 - yHat[i][j] + 1e-15)
      sum += firstTerm + secondTerm

  result = -sum / float(X.len)

proc gradient(X: seq[seq[float]], Y: seq[seq[float]], w: seq[seq[float]]): seq[seq[float]] =
  let predictions = forward(X,w)
  
  var error = newSeq[seq[float]](predictions.len)
  for i in 0..<predictions.len:
    error[i] = newSeq[float](predictions[0].len)
    for j in 0..<predictions[0].len:
      error[i][j] = predictions[i][j] - Y[i][j]

  let grad  = matmul(transpose(X), error)
  
  result = newSeq[seq[float]](grad.len)
  for i in 0..<grad.len:
    result[i] = newSeq[float](grad[0].len)
    for j in 0..<grad[0].len:
      result[i][j] = grad[i][j] / float(X.len)

proc report(iteration: int, X_train, Y_train, X_test, Y_test: seq[seq[float]], w: seq[seq[float]], Y_test_labels: seq[int]) =
  let predictions = classify(X_test, w)

  var matches = 0
  for i in 0..<Y_test_labels.len:
    if predictions[i] == Y_test_labels[i]:
      matches += 1

  let accuracy = (float(matches) * 100.0) / float(Y_test_labels.len)
  let trainingLoss = loss(X_train, Y_train, w)

  echo iteration, " - Loss: ", trainingLoss, ", ", formatFloat(accuracy, ffDecimal, 2), "%"

proc train(X_train, Y_train, X_test, Y_test: seq[seq[float]], Y_test_labels: seq[int], iterations: int, lr: float): seq[seq[float]] =
  result = newSeq[seq[float]](X_train[0].len)
  for i in 0..<X_train[0].len:
    result[i] = newSeq[float](Y_train[0].len)
    for j in 0..<Y_train[0].len:
      result[i][j] = 0.0

  # For benchmarking: start overall timer
  let overallStart = cpuTime()
  echo "=" .repeat(60)
  echo "Starting training with timing..."
  echo "=" .repeat(60)


  for iteration in 0..<iterations:
    # For bencharmking: start iteration timer
    let iterStart = cpuTime()

    report(iteration, X_train, Y_train, X_test, Y_test, result, Y_test_labels)
    let grad = gradient(X_train, Y_train, result)
 
    for i in 0..<X_train[0].len:
      for j in 0..<Y_train[0].len:
        result[i][j] = result[i][j] - (lr * grad[i][j])

    let iterTime = cpuTime() - iterStart
    if iteration < 5 or iteration mod 10 == 0:
      echo " [Iteration ", iteration, " completed in ", formatFloat(iterTime, ffDecimal, 2), "s]"
 
  report(iterations, X_train, Y_train, X_test, Y_test, result, Y_test_labels)
  
  let totalTime = cpuTime() - overallStart
  echo "=" .repeat(60)
  echo "Training complete."
  echo "Total time: ", formatFloat(totalTime, ffDecimal,2), "s"
  echo "Average per iteration: ", formatFloat(totalTime/float(iterations), ffDecimal, 2), "s"
  echo "=" .repeat(60)

echo "X_train size: ", mnist.X_train.len
echo "Y_train size: ", mnist.Y_train.len
echo "X_test size: ", mnist.X_test.len
echo "Y_test size: ", mnist.Y_test.len
let Y_test_encoded = mnist.oneHotEncode(mnist.Y_test)
let w = train(mnist.X_train, mnist.Y_train, mnist.X_test, Y_test_encoded, mnist.Y_test, iterations=200, lr=1e-5)
