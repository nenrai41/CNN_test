import math
import random
import csv
import os
from PIL import Image

# Служебные функции

def convolution(matrix: list, filter: list, step: int):
    width_of_matrix  = len(matrix[0])
    width_of_filter  = len(filter[0])
    height_of_matrix = len(matrix)
    height_of_filter = len(filter)

    width  = math.ceil((width_of_matrix  - width_of_filter  + 1) / step)
    height = math.ceil((height_of_matrix - height_of_filter + 1) / step)

    map_of_feature = [[None for _ in range(width)] for _ in range(height)]

    for i in range(height):
        for j in range(width):
            temp = 0
            for k in range(height_of_filter):
                for l in range(width_of_filter):
                    temp += matrix[k + i * step][l + j * step] * filter[k][l]
            map_of_feature[i][j] = temp
    return map_of_feature

def padding(matrix: list):
    rows = len(matrix)
    cols = len(matrix[0])
    padded = [[0 for _ in range(cols + 2)] for _ in range(rows + 2)]
    for i in range(rows):
        for j in range(cols):
            padded[i + 1][j + 1] = matrix[i][j]
    return padded

def pooling(matrix: list, size_of_pooling: int):
    width_of_matrix  = len(matrix[0])
    height_of_matrix = len(matrix)
    width  = width_of_matrix  // size_of_pooling
    height = height_of_matrix // size_of_pooling

    map_of_pooling      = [[None for _ in range(width)] for _ in range(height)]
    indexies_of_pooling = [[None for _ in range(width)] for _ in range(height)]

    for i in range(height):
        for j in range(width):
            max_val      = float('-inf')
            index_of_max = (0, 0)
            for k in range(size_of_pooling):
                for l in range(size_of_pooling):
                    x, y = i * size_of_pooling + k, j * size_of_pooling + l
                    if matrix[x][y] > max_val:
                        max_val      = matrix[x][y]
                        index_of_max = (x, y)
            map_of_pooling[i][j]      = max_val
            indexies_of_pooling[i][j] = index_of_max

    return map_of_pooling, indexies_of_pooling

def ReLU(matrix: list):
    _matrix = [row.copy() for row in matrix]
    for i,row in enumerate(_matrix):
        for j, item in enumerate(row):
            if not item >= 0:
                _matrix[i][j] = 0
    return _matrix

def ReLu_derivative(matrix: list):
    result = [[0 for _ in range(len(matrix[0]))] for _ in range(len(matrix))]
    for i, row in enumerate(matrix):
        for j, item in enumerate(row):
            if item >= 0:
                result[i][j] = 1
            else:
                result[i][j] = 0
    return result

def softmax(vector: list):
    result  = [[0] for _ in range(len(vector))]
    max_val = max(row[0] for row in vector)
    exp_sum = sum(math.exp(row[0] - max_val) for row in vector)
    for i, row in enumerate(vector):
        result[i][0] = math.exp(row[0] - max_val) / exp_sum
    return result

def flatten(matrix: list):
    vector = []
    for map_ in matrix:
        for row in map_:
            for item in row:
                vector.append(item)
    return vector

def transpose(matrix: list):
    if not isinstance(matrix[0], list):
        return [[item] for item in matrix]
    rows = len(matrix)
    cols = len(matrix[0])
    result = [[0 for _ in range(rows)] for _ in range(cols)]
    for i in range(rows):
        for j in range(cols):
            result[j][i] = matrix[i][j]
    return result

def multiply_matrix(A: list, B: list):
    m, n, p = len(A), len(A[0]), len(B[0])
    C = [[0 for _ in range(p)] for _ in range(m)]
    for i in range(m):
        for j in range(p):
            for k in range(n):
                C[i][j] += A[i][k] * B[k][j]
    return C

def cross_entropy(output: list, target: list):
    for i, row in enumerate(output):
        for j, item in enumerate(row):
            if target[i][j] != 0:
                return -target[i][j] * math.log(max(item, 1e-12))
    return 0.0

def delta_output_layer(output: list, target: list):
    result = [[0 for _ in range(len(output[0]))] for _ in range(len(output))]
    for i, row in enumerate(output):
        for j, item in enumerate(row):
            result[i][j] = item - target[i][j]
    return result

def reshape_flatten(vector, shape):
    maps, idx = [], 0
    for _ in range(shape[0]):
        map_ = []
        for _ in range(shape[1]):
            row = [vector[idx + c][0] for c in range(shape[2])]
            idx += shape[2]
            map_.append(row)
        maps.append(map_)
    return maps

def delta_pooling(matrix: list, indexies: list, shape):
    result = [[[0 for _ in range(len(shape[0][0]))]
               for _ in range(len(shape[0]))]
              for _ in range(len(shape))]
    for i, map_ in enumerate(indexies):
        for j, row in enumerate(map_):
            for k, item in enumerate(row):
                result[i][item[0]][item[1]] = matrix[i][j][k]
    return result

# FORWARD PROP. и BACK PROP.

def forward_propagation(padded, filters, weights_1, weights_2):
    conv_maps_1 = [convolution(padded, f, 1) for f in filters]
    reLus_1     = [ReLU(m) for m in conv_maps_1]

    pool_maps_1, indexies_after_pooling_1 = [], []
    for reLus_map in reLus_1:
        temp = pooling(reLus_map, 2)
        pool_maps_1.append(temp[0])
        indexies_after_pooling_1.append(temp[1])

    input_layer             = transpose(flatten(pool_maps_1))
    hidden_layer            = multiply_matrix(weights_1, input_layer)
    hidden_layer_activation = ReLU(hidden_layer)
    output_layer            = multiply_matrix(weights_2, hidden_layer_activation)
    output_layer_activation = softmax(output_layer)

    result = {'output_layer_activation': output_layer_activation, 'hidden_layer_activation' : hidden_layer_activation,
              'hidden_layer' : hidden_layer, 'input_layer' : input_layer,'pool_maps' : pool_maps_1, 'indexies_after_pooling' : indexies_after_pooling_1,
              'reLus' : reLus_1,'conv_maps' : conv_maps_1}

    return result

def filter_gradient(input_map, delta_map, filter_size):

    grad = [[0 for _ in range(filter_size)]
            for _ in range(filter_size)]

    for i in range(filter_size):
        for j in range(filter_size):

            s = 0

            for x in range(len(delta_map)):
                for y in range(len(delta_map[0])):

                    s += input_map[x+i][y+j] * delta_map[x][y]

            grad[i][j] = s

    return grad

def back_propagation(output_layer_activation, hidden_layer_activation, hidden_layer,
                     input_layer, conv_maps_1, reLus_1, pool_maps_1,
                     indexies_after_pooling_1, padded, target,
                     weights_1, weights_2, filters_layer_1, lr):

    # выходной слой
    DELTA_OUTPUT  = delta_output_layer(output_layer_activation, target)       # 10×1
    dL_dW_OUTPUT  = multiply_matrix(DELTA_OUTPUT, transpose(hidden_layer_activation))  # 10×64

    # скрытый слой
    dL_dw_input_1          = multiply_matrix(transpose(weights_2), DELTA_OUTPUT)  # 64×1
    relu_derivative_hidden = ReLu_derivative(hidden_layer)                         # 64×1

    DELTA_HIDDEN = [[0] for _ in range(len(hidden_layer))]
    for i, row in enumerate(dL_dw_input_1):
        for j, item in enumerate(row):
            if relu_derivative_hidden[i][j] != 0:
                DELTA_HIDDEN[i][j] = item * relu_derivative_hidden[i][j]

    dL_dw_INPUT = multiply_matrix(DELTA_HIDDEN, transpose(input_layer))  # 64×980

    # flatten -> pooling
    DELTA_FLATTEN      = multiply_matrix(transpose(weights_1), DELTA_HIDDEN)  # 980×1
    delta_after_flatten = reshape_flatten(DELTA_FLATTEN,
                                          (len(pool_maps_1),
                                           len(pool_maps_1[0]),
                                           len(pool_maps_1[0][0])))
    DELTA_POOLING = delta_pooling(delta_after_flatten, indexies_after_pooling_1, reLus_1)

    # ReLU свёрточного слоя
    relu_derivative_conv_maps = [ReLu_derivative(m) for m in conv_maps_1]

    DELTA_AFTER_RELU = [[[0 for _ in range(len(relu_derivative_conv_maps[0][0]))]
                         for _ in range(len(relu_derivative_conv_maps[0]))]
                        for _ in range(len(relu_derivative_conv_maps))]

    for i, map_ in enumerate(DELTA_POOLING):
        for j, row in enumerate(map_):
            for k, item in enumerate(row):
                if relu_derivative_conv_maps[i][j][k] != 0:
                    DELTA_AFTER_RELU[i][j][k] = item * relu_derivative_conv_maps[i][j][k]


    dL_dF = []

    for delta_map in DELTA_AFTER_RELU:
        grad = filter_gradient(padded, delta_map, 3)
        dL_dF.append(grad)

    # Обновление весов
    for i in range(len(weights_2)):
        for j in range(len(weights_2[0])):
            weights_2[i][j] -= lr * dL_dW_OUTPUT[i][j]

    for i in range(len(weights_1)):
        for j in range(len(weights_1[0])):
            weights_1[i][j] -= lr * dL_dw_INPUT[i][j]

    for i in range(len(filters_layer_1)):
        for j in range(len(filters_layer_1[0])):
            for k in range(len(filters_layer_1[0][0])):
                filters_layer_1[i][j][k] -= lr * dL_dF[i][j][k]

def save_weigths(matrix : list,mode : str,name:str):
    with open(name, mode) as f:
        for row in matrix:
            for item in row:
                f.write(str(item) + '\t')
            f.write('\n')

def load_weigths(name : str,size_of_matrix):
    rows = size_of_matrix[0]
    cols = size_of_matrix[1]
    result = [[None for _ in range(cols)] for _ in range(rows)]
    with open(name, mode='r') as f:
        i = 0
        for line in f:
            temp = line.split('\t')
            for j,item in enumerate(temp):
                if item != '\n':
                    result[i][j] = float(item)
            i = i + 1
    return result

def load_test_images(image_name : str):
    img = Image.open(image_name)
    pixels_flat = list(img.tobytes())
    pixels_2d = [pixels_flat[i * 28:(i + 1) * 28] for i in range(28)]
    normalized = [[pixel / 255.0 for pixel in row] for row in pixels_2d]
    return normalized

# Загрузка библиотеки mnist
def load_data(path, max_samples=1000):
    images, targets = [], []
    with open(path, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        for i, row in enumerate(reader):
            if i >= max_samples:
                break
            label  = int(row[0])
            pixels = [int(x) / 255.0 for x in row[1:]]
            image  = [pixels[r * 28:(r + 1) * 28] for r in range(28)]
            target = [[1.0] if j == label else [0.0] for j in range(10)]
            images.append(image)
            targets.append(target)
    return images, targets

isTrain = False

if isTrain:
    train_images, train_targets = load_data('mnist_train.csv', max_samples=500)
    test_images,  test_targets  = load_data('mnist_test.csv',  max_samples=500)

    print(f"Загружено: {len(train_images)} изображений")

    filters = [[[random.uniform(-0.1, 0.1) for _ in range(3)]
                         for _ in range(3)] for _ in range(5)]

    weights_1 = [[random.uniform(-0.1, 0.1) for _ in range(980)] for _ in range(64)]
    weights_2 = [[random.uniform(-0.1, 0.1) for _ in range(64)]  for _ in range(10)]

    lr     = 0.001
    EPOCHS = 5

    # Обучение

    for epoch in range(1, EPOCHS + 1):
        total_loss = 0.0
        correct = 0

        test_total_loss = 0.0
        test_correct = 0

        combined = list(zip(train_images, train_targets))
        random.shuffle(combined)
        shuffled_images, shuffled_targets = zip(*combined)

        for idx, (image, target) in enumerate(zip(shuffled_images, shuffled_targets)):
            padded = padding(image)

            result = forward_propagation(padded, filters, weights_1, weights_2)

            output_layer_activation = result['output_layer_activation']
            hidden_layer_activation = result['hidden_layer_activation']
            hidden_layer = result['hidden_layer']
            input_layer = result['input_layer']
            pool_maps_1 = result['pool_maps']
            indexies_after_pooling_1 = result['indexies_after_pooling']
            conv_maps_1 = result['conv_maps']
            reLus_1 = result['reLus']

            loss        = cross_entropy(output_layer_activation, target)

            # суммарная ошибка за эпоху
            total_loss += loss


            index_of_pred = None
            max_val_pred = float('-inf')
            for i,row in enumerate(output_layer_activation):
                for j,item in enumerate(row):
                    if item > max_val_pred:
                        max_val_pred = item
                        index_of_pred = (i,j)

            index_of_target = None
            for i,row in enumerate(target):
                for j,item in enumerate(row):
                    if item > 0:
                        index_of_target = (i,j)

            if index_of_pred == index_of_target:
                correct +=1

            back_propagation(output_layer_activation, hidden_layer_activation, hidden_layer,
                             input_layer, conv_maps_1, reLus_1, pool_maps_1,
                             indexies_after_pooling_1, padded, target,
                             weights_1, weights_2, filters, lr)

        avg_loss = total_loss / len(train_images)
        acc = (correct / len(train_images))*100

        print(f"Epoch {epoch} | loss: {avg_loss:.3f} | acc: {acc:.1f}%")

        #дифференцированный зачет для сети
        for (image,target) in zip(test_images, test_targets):

            padded = padding(image)

            result = forward_propagation(padded, filters, weights_1, weights_2)

            output_layer_activation = result['output_layer_activation']

            loss = cross_entropy(output_layer_activation, target)

            test_total_loss += loss

            index_of_pred = None
            max_val_pred = float('-inf')
            for i, row in enumerate(output_layer_activation):
                for j, item in enumerate(row):
                    if item > max_val_pred:
                        max_val_pred = item
                        index_of_pred = (i, j)

            index_of_target = None
            for i, row in enumerate(target):
                for j, item in enumerate(row):
                    if item > 0:
                        index_of_target = (i, j)

            if index_of_pred == index_of_target:
                test_correct += 1

        avg_loss_test = test_total_loss / len(test_images)
        acc_test = (test_correct / len(test_images)) * 100

        print(f"Test data:\tEpoch {epoch} | loss: {avg_loss_test:.3f} | acc: {acc_test:.1f}%")

    folder_name = 'weights'
    if not os.path.exists(folder_name):
        os.mkdir(folder_name)

    save_weigths(weights_1,'w', f'{folder_name}\weights_1.txt')
    save_weigths(weights_2,'w', f'{folder_name}\weights_2.txt')

    for i, filter in enumerate(filters):
            save_weigths(filter, 'w', f'{folder_name}\\filter_{i}.txt')

else:
    weights_folder = 'weights_60000_samples_5_epoch'
    images_folder = 'noisy'
    correct = 0
    total = 0

    weights_1 = load_weigths(f'{weights_folder}\\weights_1.txt', [64, 980])
    weights_2 = load_weigths(f'{weights_folder}\\weights_2.txt', [10, 64])
    filters = [[] for _ in range(5)]
    for i in range(len(filters)):
        filters[i] = load_weigths(f'{weights_folder}\\filter_{i}.txt', [3, 3])

    for filename in os.listdir(images_folder):
        if not filename.endswith('.png'):
            continue

        # парсим имя файла: 0_label_7_noise_0.3.png
        parts = filename.replace('.png', '').split('_')
        true_label = int(parts[2])  # цифра на картинке

        image_path = os.path.join(images_folder, filename)
        input_image = load_test_images(image_path)
        padded = padding(input_image)

        result = forward_propagation(padded, filters, weights_1, weights_2)
        output_layer_activation = result['output_layer_activation']

        max_val = float('-inf')
        pred = 0
        for i, row in enumerate(output_layer_activation):
            for j, item in enumerate(row):
                if item > max_val:
                    max_val = item
                    pred = i

        is_correct = pred == true_label
        if is_correct:
            correct += 1
        total += 1

        print(
            f"{filename:<35} | истина: {true_label} | предсказание: {pred} | вероятность: {max_val:.4f} | {'✓' if is_correct else '✗'}")

    print(f"\nИтого: {correct}/{total} ({correct / total * 100:.1f}%)")








