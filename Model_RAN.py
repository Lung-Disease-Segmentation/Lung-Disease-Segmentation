import warnings
from Evaluation import evaluation
from ResidualAttentionNetwork import ResidualAttentionNetwork
import tensorflow as tf
from tensorflow.python.keras.callbacks import ModelCheckpoint, EarlyStopping, CSVLogger
import numpy as np

warnings.filterwarnings("ignore")

def Model_RAN(train_data, train_target, test_data, test_target, BS=None):
    if BS is None:
        BS = 4

    IMAGE_WIDTH = 32
    IMAGE_HEIGHT = 32

    IMAGE_CHANNELS = 3
    IMAGE_SHAPE = (IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS)

    X_test = np.zeros((test_data.shape[0], IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS), dtype=np.uint8)
    X_train = np.zeros((train_data.shape[0], IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS), dtype=np.uint8)

    for i in range(train_data.shape[0]):
        X_train[i, :, :, :] = np.resize(train_data[i, :], (IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS))

    for i in range(test_data.shape[0]):
        X_test[i, :, :, :] = np.resize(test_data[i, :], (IMAGE_WIDTH, IMAGE_HEIGHT, IMAGE_CHANNELS))

    batch_size = 32

    num_classes = train_target.shape[1]

    STEP_SIZE_TRAIN = len(train_data) // batch_size

    model_path = "/pylon5/cc5614p/deopha32/Saved_Models/cvd-model.h5"

    # early_stop = EarlyStopping(monitor='val_acc',  verbose=1, patience=50)
    checkpoint = ModelCheckpoint(model_path, monitor='val_acc', verbose=1, save_best_only=True)
    csv_logger = CSVLogger("/pylon5/cc5614p/deopha32/Saved_Models/cvd-model-history.csv", append=True)

    callbacks = [checkpoint, csv_logger]

    # Model Training
    with tf.device('/gpu:0'):
        model = ResidualAttentionNetwork(
            input_shape=IMAGE_SHAPE,
            n_classes=num_classes,
            activation='softmax').build_model()
        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model.summary()
        try:
            history = model.fit(X_train, steps_per_epoch=STEP_SIZE_TRAIN, verbose=0, callbacks=callbacks,
                                epochs=50, batch_size=BS, use_multiprocessing=True, workers=40)
        except:
            pass
        score = model.predict(X_test)
        eval = evaluation(score, test_target)
        score[score >= 0.5] = 1
        score[score < 0.5] = 0
    return eval, score
