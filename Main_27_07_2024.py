import numpy as np
import cv2 as cv
import os
from sklearn.preprocessing import LabelEncoder
import pydicom as dicom
from numpy import matlib
from BWO import BWO
from CO import CO
from Global_Vars import Global_Vars
from Model_ARR import Model_ARR
from Model_CNN import Model_CNN
from Model_DenseNet import Model_DenseNet
from Model_MCA_RU import Model_MCA_RU
from Model_RAN import Model_RAN
from Model_ResUnet import Model_ResUnet
from Model_Trans_Unet import Model_Trans_Unet
from Model_Trans_Unet_plus_plus import Model_Trans_Unet_plus_plus
from Model_UNET import Model_Unet
from Obj_fun import objfun_cls
import json
import SimpleITK as sitk
from PROPOSED import PROPOSED
from Plot_results import *
from SBOA import SBOA
from SLOA import SLOA

no_of_dataset = 2


# Read the Dataset 1
an = 0
if an == 1:
    Datasets = './Datasets/Dataset_1/chest_xray/'
    Datasets_path = os.listdir(Datasets)
    Images = []
    Targ = []
    count = 0
    for n in range(len(Datasets_path)):
        Dataset_fold = Datasets + Datasets_path[n]
        Data_fold = os.listdir(Dataset_fold)
        for i in range(len(Data_fold)):
            Data_classes = Dataset_fold + '/' + Data_fold[i]
            Image_path = os.listdir(Data_classes)
            for j in range(len(Image_path)):
                print(n, len(Datasets_path), i, len(Data_fold), j, len(Image_path), count)
                img_dir = Data_classes + '/' + Image_path[j]
                image = cv.imread(img_dir)
                image = cv.resize(image, (512, 512))
                image = np.uint8(image)

                names = img_dir.split('/')[-2]
                count += 1
                Targ.append(names)
                Images.append(image)
    label_encoder = LabelEncoder()
    Tar_encoded = label_encoder.fit_transform(Targ)
    class_tar = np.reshape(Tar_encoded, (-1,1))
    index = np.arange(len(Images))
    np.random.shuffle(index)
    Images = np.asarray(Images)
    Shuffled_Images = Images[index]
    Shuffled_Target = class_tar[index]
    np.save('Index_1.npy', index)
    np.save('Images_1.npy', Shuffled_Images)
    np.save('Targets_1.npy', Shuffled_Target)


# Read the Dataset 2
an = 0
if an == 1:
    Datasets = './Datasets/Dataset_2/TB_Chest_Radiography_Database/'
    Dataset_path = os.listdir(Datasets)
    Images = []
    Targets = []
    count = 0
    for n in range(len(Dataset_path)):
        Data_classes = Datasets + Dataset_path[n]
        if os.path.isdir(Data_classes):
            Image_path = os.listdir(Data_classes)
            for j in range(len(Image_path)):
                print(n, len(Dataset_path), j, len(Image_path), count)
                img_dir = Data_classes + '/' + Image_path[j]
                image = cv.imread(img_dir)
                image = cv.resize(image, (512, 512))
                image = np.uint8(image)

                names = img_dir.split('/')[-2]
                count += 1
                Targets.append(names)
                Images.append(image)
    label_encoder = LabelEncoder()
    Tar_encoded = label_encoder.fit_transform(Targets)
    class_tar = Tar_encoded.reshape(-1, 1)
    index = np.arange(len(Images))
    np.random.shuffle(index)
    Images = np.asarray(Images)
    Shuffled_Images = Images[index]
    Shuffled_Target = class_tar[index]
    np.save('Index_2.npy', index)
    np.save('Images_2.npy', Shuffled_Images)
    np.save('Targets_2.npy', Shuffled_Target)


# Generate Ground Truth
an = 0
if an == 1:
    for n in range(no_of_dataset):
        Ground_truth = []
        Images = np.load('Images_'+str(n+1)+'.npy', allow_pickle=True)
        for i in range(len(Images)):
            print(i, len(Images))
            image = Images[i]
            image = image.astype('uint8')
            image = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
            blurred = cv.GaussianBlur(image, (5, 5), 0)
            _, thresholded = cv.threshold(blurred, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
            inverted_thresh = cv.bitwise_not(thresholded)
            kernel = np.ones((5, 5), np.uint8)
            morph = cv.morphologyEx(inverted_thresh, cv.MORPH_OPEN, kernel)

            Ground_truth.append(morph)
        np.save('Ground_Truth_' + str(n + 1) + '.npy', Ground_truth)


# Segmentation
an = 0
if an == 1:
    for n in range(no_of_dataset):
        Data_path = './Images/Original_images/Dataset_' + str(n + 1)
        Data = np.load('Images_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the Data
        Target = np.load('Ground_Truth_' + str(n + 1) + '.npy', allow_pickle=True)  # Load the ground truth
        Unet = Model_Unet(Data_path)
        Res_Unet = Model_ResUnet(Data, Target)
        Trans_Unet = Model_Trans_Unet(Data, Target)
        Ada_F_ANN = Model_Trans_Unet_plus_plus(Data, Target)
        Proposed = Model_MCA_RU(Data, Target)
        Seg = [Unet, Res_Unet, Trans_Unet, Ada_F_ANN, Proposed]
        np.save('Segmented_image_' + str(n + 1) + '.npy', Proposed)
        np.save('Seg_img_' + str(n + 1) + '.npy', Seg)

# optimization For classification
an = 0
if an == 1:
    FITNESS = []
    BESTSOL = []
    for n in range(no_of_dataset):
        Feat = np.load('Segmented_image_' + str(n + 1) + '.npy', allow_pickle=True)
        Target = np.load('Targets_' + str(n + 1) + '.npy', allow_pickle=True)
        Global_Vars.Feat = Feat
        Global_Vars.Target = Target
        Npop = 10
        Chlen = 3  # Hidden Neuron Count, Epoch, Steps per epoch in Revisiting ResNets
        xmin = matlib.repmat(np.asarray([5, 5, 5]), Npop, 1)
        xmax = matlib.repmat(np.asarray([255, 50, 250]), Npop, 1)
        fname = objfun_cls
        initsol = np.zeros((Npop, Chlen))
        for p1 in range(initsol.shape[0]):
            for p2 in range(initsol.shape[1]):
                initsol[p1, p2] = np.random.uniform(xmin[p1, p2], xmax[p1, p2])
        Max_iter = 50

        print("BWO...")
        [bestfit1, fitness1, bestsol1, time1] = BWO(initsol, fname, xmin, xmax, Max_iter)  # BWO

        print("CO...")
        [bestfit2, fitness2, bestsol2, time2] = CO(initsol, fname, xmin, xmax, Max_iter)  # CO

        print("SBOA...")
        [bestfit3, fitness3, bestsol3, time3] = SBOA(initsol, fname, xmin, xmax, Max_iter)  # SBOA

        print("SLOA...")
        [bestfit4, fitness4, bestsol4, time4] = SLOA(initsol, fname, xmin, xmax, Max_iter)  # SLOA

        print("PROPOSED...")
        [bestfit5, fitness5, bestsol5, time5] = PROPOSED(initsol, fname, xmin, xmax, Max_iter)  # Enhanced SLOA

        BestSol_CLS = [bestsol1.squeeze(), bestsol2.squeeze(), bestsol3.squeeze(), bestsol4.squeeze(),
                       bestsol5.squeeze()]
        fitness = [fitness1.squeeze(), fitness2.squeeze(), fitness3.squeeze(), fitness4.squeeze(), fitness5.squeeze()]

        BESTSOL.append(BestSol_CLS)
        FITNESS.append(fitness)

    np.save('Fitness.npy', np.asarray(FITNESS))
    np.save('BestSol_CLS.npy', np.asarray(BESTSOL))


# KFOLD - Classification
an = 0
if an == 1:
    EVAL_ALL = []
    for n in range(no_of_dataset):
        Feat = np.load('Segmented_image_' + str(n + 1) + '.npy', allow_pickle=True)
        Target = np.load('Targets_' + str(n + 1) + '.npy', allow_pickle=True)
        BestSol = np.load('BestSol_CLS.npy', allow_pickle=True)[n]
        K = 5
        Per = 1 / 5
        Perc = round(Feat.shape[0] * Per)
        eval = []
        for i in range(K):
            Eval = np.zeros((10, 25))
            Test_Data = Feat[i * Perc: ((i + 1) * Perc), :]
            Test_Target = Target[i * Perc: ((i + 1) * Perc), :]
            test_index = np.arange(i * Perc, ((i + 1) * Perc))
            total_index = np.arange(Feat.shape[0])
            train_index = np.setdiff1d(total_index, test_index)
            Train_Data = Feat[train_index, :]
            Train_Target = Target[train_index, :]
            for j in range(BestSol.shape[0]):
                sol = np.round(BestSol[j, :]).astype(np.int16)
                Eval[j, :], pred_0 = Model_ARR(Train_Data, Train_Target, Test_Data, Test_Target, sol=sol)
            Eval[5, :], pred_1 = Model_CNN(Train_Data, Train_Target, Test_Data, Test_Target)
            Eval[6, :], pred_2 = Model_RAN(Train_Data, Train_Target, Test_Data, Test_Target)
            Eval[7, :], pred_3 = Model_DenseNet(Train_Data, Train_Target, Test_Data, Test_Target)
            Eval[8, :], pred_4 = Model_ARR(Train_Data, Train_Target, Test_Data, Test_Target)
            Eval[9, :] = Eval[4, :]
            eval.append(Eval)
        EVAL_ALL.append(eval)
    np.save('Eval_all_Fold.npy', np.asarray(EVAL_ALL))


plot_conv()
ROC_curve()
Plot_Kfold()
Plot_batchsize()
plot_results_Seg()
Segmentation_Images()
Sample_images()
