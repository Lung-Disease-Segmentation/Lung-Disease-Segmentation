import numpy as np
from keras.models import Model
from keras.layers import Input, Conv2D, MaxPooling2D, UpSampling2D, concatenate, BatchNormalization, Activation
from keras.optimizers import Adam


def conv_block(x, filters, kernel_size=(3, 3), padding="same", activation="relu"):
    x = Conv2D(filters, kernel_size, padding=padding)(x)
    x = BatchNormalization()(x)
    x = Activation(activation)(x)
    return x


def dense_block(x, filters, blocks):
    for _ in range(blocks):
        conv = conv_block(x, filters)
        x = concatenate([x, conv], axis=-1)
    return x


def transition_block(x, filters):
    x = conv_block(x, filters, kernel_size=(1, 1))
    x = MaxPooling2D(pool_size=(2, 2))(x)
    return x


def aspp_block(x, filters):
    shape = x.shape
    y1 = Conv2D(filters, (1, 1), padding="same")(x)
    y1 = BatchNormalization()(y1)
    y1 = Activation("relu")(y1)

    y2 = Conv2D(filters, (3, 3), padding="same", dilation_rate=6)(x)
    y2 = BatchNormalization()(y2)
    y2 = Activation("relu")(y2)

    y3 = Conv2D(filters, (3, 3), padding="same", dilation_rate=12)(x)
    y3 = BatchNormalization()(y3)
    y3 = Activation("relu")(y3)

    y4 = Conv2D(filters, (3, 3), padding="same", dilation_rate=18)(x)
    y4 = BatchNormalization()(y4)
    y4 = Activation("relu")(y4)

    y = concatenate([y1, y2, y3, y4], axis=-1)
    y = Conv2D(filters, (1, 1), padding="same")(y)
    y = BatchNormalization()(y)
    y = Activation("relu")(y)

    return y


def unet_pp(input_shape, num_classes):
    inputs = Input(shape=input_shape)

    # Encoder
    c1 = dense_block(inputs, 64, 2)
    p1 = transition_block(c1, 64)

    c2 = dense_block(p1, 128, 2)
    p2 = transition_block(c2, 128)

    c3 = dense_block(p2, 256, 2)
    p3 = transition_block(c3, 256)

    c4 = dense_block(p3, 512, 2)
    p4 = transition_block(c4, 512)

    c5 = dense_block(p4, 1024, 2)

    # ASPP
    aspp = aspp_block(c5, 1024)

    # Decoder
    u4 = UpSampling2D(size=(2, 2))(aspp)
    u4 = concatenate([u4, c4])
    u4 = dense_block(u4, 512, 2)

    u3 = UpSampling2D(size=(2, 2))(u4)
    u3 = concatenate([u3, c3])
    u3 = dense_block(u3, 256, 2)

    u2 = UpSampling2D(size=(2, 2))(u3)
    u2 = concatenate([u2, c2])
    u2 = dense_block(u2, 128, 2)

    u1 = UpSampling2D(size=(2, 2))(u2)
    u1 = concatenate([u1, c1])
    u1 = dense_block(u1, 64, 2)

    outputs = Conv2D(num_classes, (1, 1), activation='softmax')(u1)

    model = Model(inputs=[inputs], outputs=[outputs])
    return model


def Model_Trans_Unet_plus_plus(Data, Target):
    input_shape = (256, 256, 3)
    num_classes = 3
    Train_Temp = np.zeros((Data.shape[0], input_shape[0], input_shape[1], input_shape[2]))
    for i in range(Data.shape[0]):
        Train_Temp[i, :] = np.resize(Data[i], (input_shape[0], input_shape[1], input_shape[2]))
    Train_X = Train_Temp.reshape(Train_Temp.shape[0], input_shape[0], input_shape[1], input_shape[2])

    Test_Temp = np.zeros((Target.shape[0], input_shape[0], input_shape[1], input_shape[2]))
    for i in range(Target.shape[0]):
        Test_Temp[i, :] = np.resize(Target[i], (input_shape[0], input_shape[1], input_shape[2]))
    Train_Y = Test_Temp.reshape(Test_Temp.shape[0], input_shape[0], input_shape[1], input_shape[2])

    model = unet_pp(input_shape, num_classes)
    model.summary()

    model.compile(optimizer=Adam(), loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(Train_X, Train_Y, epochs=10)
    pred = model.predict(Data)
    return pred
