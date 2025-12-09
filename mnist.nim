import math, streams

proc readBigEndianInt32*(stream: Stream): int32 =
    let byte0 = int32(stream.readUint8())  # Most significant byte
    let byte1 = int32(stream.readUint8())
    let byte2 = int32(stream.readUint8())
    let byte3 = int32(stream.readUint8())  # Least significant byte
    
    # Combine into 32-bit integer (big-endian order)
    # Shift each byte to its position and OR them together
    return (byte0 shl 24) or (byte1 shl 16) or (byte2 shl 8) or byte3
 
proc loadImages*(filename:string): seq[seq[float]] =
  var stream:Stream

  stream = newFileStream(filename, fmRead)
 
  # Read the first 16 bytes of the file
  let magicNumber = readBigEndianInt32(stream)
  let nImages = readBigEndianInt32(stream)
  let nRows = readBigEndianInt32(stream)
  let nCols = readBigEndianInt32(stream) 

  let pixelsPerImage = nRows * nCols

  echo "Magic number: ", magicNumber
  echo "Number of images to load: ", nImages
  echo "Rows: ", nRows, ", Cols: ", nCols

  result = newSeq[seq[float]](nImages)  
  
  for imageIndex in 0..<nImages:
    result[imageIndex] = newSeq[float](pixelsPerImage)
    for pixelIndex in 0..<pixelsPerImage:
      let byteValue = stream.readUint8()
      result[imageIndex][pixelIndex] = float(byteValue)
  
  stream.close()
  echo "Images loaded: ", result.len

proc prependBias*(X: seq[seq[float]]): seq[seq[float]] =
  let nRows = X.len
  let oldCols = X[0].len
  let newCols = oldCols + 1

  result = newSeq[seq[float]](nRows)

  for i in 0..<nRows:
    result[i] = newSeq[float](newCols)
    result[i][0] = 1.0
    for j in 0..<oldCols:
      result[i][j+1] = X[i][j]

proc loadLabels*(filename:string): seq[int] =
  var stream: Stream
  stream = newFileStream(filename, fmRead)

  let magicNumber = readBigEndianInt32(stream)
  let nLabels = readBigEndianInt32(stream)
  
  result = newSeq[int](nLabels)
  
  for i in 0..<nLabels:
    result[i] = int(stream.readUint8())
  
  stream.close()
  echo "Labels loaded."

proc oneHotEncode*(Y: seq[int]): seq[seq[float]] = 
  let nLabels = Y.len
  let nClasses = 10
 
  result = newSeq[seq[float]](nLabels)

  for i in 0..<nLabels:
    result[i] = newSeq[float](nClasses)
    for j in 0..<nClasses:
      result[i][j] = 0.0
    let label = Y[i] 
    result[i][label] = 1.0

echo "Loading MNIST data..."

let X_train* = prependBias(loadImages("train-images-idx3-ubyte"))
let X_test* = prependBias(loadImages("t10k-images-idx3-ubyte"))

let Y_train_unencoded* = loadLabels("train-labels-idx1-ubyte")
let Y_train* = oneHotEncode(Y_train_unencoded)
let Y_test* = loadLabels("t10k-labels-idx1-ubyte")

echo "MNIST data loaded."
