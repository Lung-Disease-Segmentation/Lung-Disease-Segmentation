import numpy as np
import tensorflow as tf


def res_block_initial(x, num_filters, kernel_size, strides, name):
    if len(num_filters) == 1:
        num_filters = [num_filters[0], num_filters[0]]

    x1 = tf.keras.layers.Conv2D(filters=num_filters[0],
                                kernel_size=kernel_size,
                                strides=strides[0],
                                padding='same',
                                name=name + '_1')(x)
    x1 = tf.keras.layers.BatchNormalization()(x1)
    x1 = tf.keras.layers.Activation('relu')(x1)

    x1 = tf.keras.layers.Conv2D(filters=num_filters[1],
                                kernel_size=kernel_size,
                                strides=strides[1],
                                padding='same',
                                name=name + '_2')(x1)

    x = tf.keras.layers.Conv2D(filters=num_filters[-1],
                               kernel_size=1,
                               strides=1,
                               padding='same',
                               name=name + '_shortcut')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x1 = tf.keras.layers.Add()([x, x1])

    return x1


def res_block(x, num_filters, kernel_size, strides, name):
    if len(num_filters) == 1:
        num_filters = [num_filters[0], num_filters[0]]

    x1 = tf.keras.layers.BatchNormalization()(x)
    x1 = tf.keras.layers.Activation('relu')(x1)

    x1 = tf.keras.layers.Conv2D(filters=num_filters[0],
                                kernel_size=kernel_size,
                                strides=strides[0],
                                padding='same',
                                name=name + '_1')(x1)
    x1 = tf.keras.layers.BatchNormalization()(x1)
    x1 = tf.keras.layers.Activation('relu')(x1)

    x1 = tf.keras.layers.Conv2D(filters=num_filters[1],
                                kernel_size=kernel_size,
                                strides=strides[1],
                                padding='same',
                                name=name + '_2')(x1)

    x = tf.keras.layers.Conv2D(filters=num_filters[-1],
                               kernel_size=1,
                               strides=strides[0],
                               padding='same',
                               name=name + '_shortcut')(x)
    x = tf.keras.layers.BatchNormalization()(x)
    x1 = tf.keras.layers.Add()([x, x1])

    return x1


def upsample(x, target_size):
    x_resized = tf.keras.layers.Lambda(lambda x: tf.image.resize(x, target_size))(x)
    return x_resized


def encoder(x, num_filters, kernel_size):
    x = res_block_initial(x, [num_filters[0]], kernel_size, strides=[1, 1], name='layer1')
    encoder_output = [x]

    for i in range(1, len(num_filters)):
        layer = 'encoder_layer' + str(i)
        x = res_block(x, [num_filters[i]], kernel_size, strides=[2, 1], name=layer)
        encoder_output.append(x)

    return encoder_output


def decoder(x, encoder_output, num_filters, kernel_size):
    for i in range(1, len(num_filters) + 1):
        layer = 'decoder_layer' + str(i)
        target_size = encoder_output[-i].shape[1:3]
        x = upsample(x, target_size)
        x = tf.keras.layers.Concatenate(axis=-1)([x, encoder_output[-i]])
        x = res_block(x, [num_filters[-i]], kernel_size, strides=[1, 1], name=layer)

    return x


def mca_ru(input_size, num_filters, kernel_size, num_channels, num_classes):
    x = tf.keras.Input(shape=[input_size, input_size, num_channels])
    encoder_output = encoder(x, num_filters, kernel_size)

    bridge = res_block(encoder_output[-1], [num_filters[-1] * 2], kernel_size, strides=[2, 1], name='bridge')
    decoder_output = decoder(bridge, encoder_output, num_filters, kernel_size)

    output = tf.keras.layers.Conv2D(num_classes, kernel_size, strides=1, padding='same', name='output')(decoder_output)
    model = tf.keras.Model(x, output)

    return model

# Multi-scale Cross Attention ResUnet++ (MCA-RU)
def Model_MCA_RU(Images, GT, sol=None):
    if sol is None:
        sol = [4, 50, 0, 5, 0]
    num_classes = 3
    IMG_SIZE = 224
    num_filters = [64, 128, 256, 512]
    kernel_size = 3
    num_channels = 3

    Train_X = np.zeros((Images.shape[0], IMG_SIZE, IMG_SIZE, num_channels))
    Test_X = np.zeros((GT.shape[0], IMG_SIZE, IMG_SIZE, num_classes))

    model = mca_ru(IMG_SIZE, num_filters, kernel_size, num_channels, num_classes)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

    model.summary()
    model.fit(Train_X, Test_X, epochs=sol[1], batch_size=32, verbose=1)

    Predict = model.predict(Train_X)
    return Predict
