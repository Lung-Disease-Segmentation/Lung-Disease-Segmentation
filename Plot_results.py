import numpy as np
import cv2 as cv
import warnings
from keras.src.utils import to_categorical
from matplotlib import pylab
from sklearn.metrics import roc_curve
from itertools import cycle
from prettytable import PrettyTable
import matplotlib.pyplot as plt
import matplotlib
warnings.filterwarnings("ignore")

no_of_dataset = 2


def stats(val):
    v = np.zeros(5)
    v[0] = max(val)
    v[1] = min(val)
    v[2] = np.mean(val)
    v[3] = np.median(val)
    v[4] = np.std(val)
    return v


def plot_conv():
    matplotlib.use('Qt5Agg')
    Fitness = np.load('Fitness.npy', allow_pickle=True)
    Algorithm = ['TERMS', 'BWO-ARRNet', 'CO-ARRNet', 'SBOA-ARRNet', 'SLOA-ARRNet', 'SSLO-ARRNet']
    Terms = ['Worst', 'Best', 'Mean', 'Median', 'Std']
    for n in range(no_of_dataset):

        Conv_Graph = np.zeros((Fitness.shape[1], 5))
        for j in range(len(Algorithm) - 1):
            Conv_Graph[j, :] = stats(Fitness[n, j, :])

        Table = PrettyTable()
        Table.add_column(Algorithm[0], Terms)
        for j in range(len(Algorithm) - 1):
            Table.add_column(Algorithm[j + 1], Conv_Graph[j, :])
        print('-------------------------------------------------- Statistical Report Dataset 1',
              ' --------------------------------------------------')
        print(Table)
    for n in range(Fitness.shape[0]):
        length = np.arange(Fitness.shape[-1])
        Conv_Graph = Fitness[n]

        plt.plot(length, Conv_Graph[0, :], color='#f97306', linewidth=3, label='BWO-ARRNet')
        plt.plot(length, Conv_Graph[1, :], color='#3d7afd', linewidth=3, label='CO-ARRNet')
        plt.plot(length, Conv_Graph[2, :], color='#b9ff66', linewidth=3, label='SBOA-ARRNet')
        plt.plot(length, Conv_Graph[3, :], color='#bb3f3f', linewidth=3, label='SLOA-ARRNet')
        plt.plot(length, Conv_Graph[4, :], color='k', linewidth=3, label='SSLO-ARRNet')
        plt.xlabel('Iteration')
        plt.ylabel('Cost Function')
        plt.legend(loc=1)
        plt.savefig("./Results/Convergence_Dataset_%s.png" % (n + 1))
        fig = pylab.gcf()
        fig.canvas.manager.set_window_title('Convergence curve')
        plt.show()


def ROC_curve():
    lw = 2
    cls = ['CNN', 'RAN', 'DenseNet', 'RRNet', 'SSLO-ARRNet']
    for n in range(no_of_dataset):
        Actual = np.load('Targets_' + str(n + 1) + '.npy', allow_pickle=True).astype('int')
        colors = cycle(["#fe2f4a", "#0165fc", "#ffff14", "lime", "black"])
        for i, color in zip(range(len(cls)), colors):
            Predicted = np.load('Y_Score_' + str(n + 1) + '.npy', allow_pickle=True)[i]
            false_positive_rate1, true_positive_rate1, threshold1 = roc_curve(Actual.ravel(), Predicted.ravel())
            plt.plot(false_positive_rate1, true_positive_rate1, color=color, lw=lw, label=cls[i],)
        plt.plot([0, 1], [0, 1], "k--", lw=lw)
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ROC Curve")
        plt.legend(loc="lower right")
        path = "./Results/ROC_Dataset_%s.png" % (n + 1)
        fig = pylab.gcf()
        fig.canvas.manager.set_window_title('ROC curve')
        plt.savefig(path)
        plt.show()


def Plot_Kfold():
    eval = np.load('Eval_ALL_Fold.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'FOR', 'NPV', 'FDR', 'F1_score',
             'MCC', 'pt', 'ba', 'fm', 'bm', 'mk', 'PLHR', 'lrminus', 'dor', 'prevalence', 'TS']
    Graph_Terms = [0, 1, 3, 5, 7, 10]
    for n in range(eval.shape[0]):
        for j in range(len(Graph_Terms)):
            Graph = np.zeros((eval.shape[1], eval.shape[2]))
            for k in range(eval.shape[1]):
                for l in range(eval.shape[2]):
                    Graph[k, l] = eval[n, k, l, Graph_Terms[j] + 4]

            X = np.arange(Graph.shape[0])

            plt.plot(X, Graph[:, 0], color='#f97306', linewidth=4, marker='o', markerfacecolor='blue', markersize=8,
                     label="BWO-ARRNet")
            plt.plot(X, Graph[:, 1], color='#0cff0c', linewidth=4, marker='o', markerfacecolor='red', markersize=8,
                     label="CO-ARRNet")
            plt.plot(X, Graph[:, 2], color='#0504aa', linewidth=4, marker='o', markerfacecolor='green', markersize=8,
                     label="SBOA-ARRNet")
            plt.plot(X, Graph[:, 3], color='#ffa756', linewidth=4, marker='o', markerfacecolor='yellow', markersize=8,
                     label="SLOA-ARRNet")
            plt.plot(X, Graph[:, 4], color='black', linewidth=4, marker='o', markerfacecolor='cyan', markersize=8,
                     label="SSLO-ARRNet")
            plt.xticks(X, ('1', '2', '3', '4', '5'))
            plt.xlabel('K fold', fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')
            plt.ylabel(Terms[Graph_Terms[j]], fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.14), ncol=3, fancybox=True, shadow=False)
            path = "./Results/K fold_%s_Dataset_%s_line.png" % (Terms[Graph_Terms[j]], n + 1)
            fig = pylab.gcf()
            fig.canvas.manager.set_window_title('K fold vs ' + Terms[Graph_Terms[j]])
            plt.savefig(path)
            plt.show()

            fig = plt.figure()
            ax = fig.add_axes([0.12, 0.1, 0.8, 0.8])
            X = np.arange(Graph.shape[0])

            ax.bar(X + 0.00, Graph[:, 5], color='#ad8150', edgecolor='w', width=0.15, label="CNN")
            ax.bar(X + 0.15, Graph[:, 6], color='#75bbfd', edgecolor='w', width=0.15, label="RAN")
            ax.bar(X + 0.30, Graph[:, 7], color='#e50000', edgecolor='w', width=0.15, label="DenseNet")
            ax.bar(X + 0.45, Graph[:, 8], color='#bf77f6', edgecolor='w', width=0.15, label="RRNet")
            ax.bar(X + 0.60, Graph[:, 4], color='k', edgecolor='w', width=0.15, label="SSLO-ARRNet")
            plt.xticks(X + 0.15, ('1', '2', '3', '4', '5'))
            plt.xlabel('K fold', fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')
            plt.ylabel(Terms[Graph_Terms[j]], fontname="Arial", fontsize=12, fontweight='bold', color='#35530a')
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.14), ncol=3, fancybox=True, shadow=False)
            path = "./Results/K fold_%s_Dataset_%s_bar.png" % (Terms[Graph_Terms[j]], n + 1)
            plt.tight_layout()
            fig = pylab.gcf()
            fig.canvas.manager.set_window_title('k Fold vs ' + Terms[Graph_Terms[j]])
            plt.savefig(path)
            plt.show()


def Plot_batchsize():
    eval = np.load('Eval_ALL_BS.npy', allow_pickle=True)
    Terms = ['Accuracy', 'Sensitivity', 'Specificity', 'Precision', 'FPR', 'FNR', 'FOR', 'NPV', 'FDR', 'F1_score',
             'MCC', 'pt', 'ba', 'fm', 'bm', 'mk', 'PLHR', 'lrminus', 'dor', 'prevalence', 'TS']
    Table_Term = [0, 2, 4, 6, 8, 10]
    Batch_size = ['4', '8', '16', '32', '48']

    Algorithm = ['TERMS', 'BWO-ARRNet', 'CO-ARRNet', 'SBOA-ARRNet', 'SLOA-ARRNet', 'SSLO-ARRNet']
    Classifier = ['TERMS', 'CNN', 'RAN', 'DenseNet', 'RRNet', 'SSLO-ARRNet']
    for n in range(eval.shape[0]):
        for k in range(eval.shape[1]):
            value = eval[n, k, :, 4:]
            Table = PrettyTable()
            Table.add_column(Algorithm[0], (np.asarray(Terms))[np.asarray(Table_Term)])
            for j in range(len(Algorithm) - 1):
                Table.add_column(Algorithm[j + 1], value[j, Table_Term])
            print('-------------------------------------------------- ', str(Batch_size[k]), ' Batch size ',
                  'Algorithm Comparison of Dataset ', str(n + 1), '--------------------------------------------------')
            print(Table)
            Table = PrettyTable()
            Table.add_column(Classifier[0], (np.asarray(Terms))[np.asarray(Table_Term)])
            for j in range(len(Classifier) - 1):
                Table.add_column(Classifier[j + 1], value[len(Algorithm) + j - 1, Table_Term])
            print('-------------------------------------------------- ', str(Batch_size[k]), ' Batch size ',
                  'Classifier Comparison of Dataset ', str(n + 1), '--------------------------------------------------')
            print(Table)


def plot_results_Seg():
    Eval_all = np.load('Eval_all_seg.npy', allow_pickle=True)
    Terms = ['Dice Coefficient', 'Jaccard', 'Accuracy', 'PSNR', 'MSE', 'Sensitivity', 'Specificity', 'Precision', 'FPR',
             'FNR', 'NPV', 'FDR', 'F1-Score', 'MCC']

    for n in range(Eval_all.shape[0]):
        value_all = Eval_all[n]
        stats = np.zeros((Eval_all.shape[-1] - 4, Eval_all.shape[1] + 4, 5))  # (METRICS, ALGORITHM, STATS)
        for i in range(4, Eval_all.shape[-1] - 9):
            for j in range(Eval_all.shape[1] + 4):
                if j < value_all.shape[0]:
                    stats[i, j, 0] = np.max(value_all[j][:, i])
                    stats[i, j, 1] = np.min(value_all[j][:, i])
                    stats[i, j, 2] = np.mean(value_all[j][:, i])
                    stats[i, j, 3] = np.median(value_all[j][:, i])
                    stats[i, j, 4] = np.std(value_all[j][:, i])

            X = np.arange(stats.shape[2])
            fig = plt.figure()
            ax = fig.add_axes([0.12, 0.10, 0.8, 0.8])

            ax.bar(X + 0.00, stats[i, 0, :], color='#fc2647', edgecolor='k', width=0.10, label="UNET")
            ax.bar(X + 0.10, stats[i, 1, :], color='#2ee8bb', edgecolor='k', width=0.10, label="RESUNET")
            ax.bar(X + 0.20, stats[i, 2, :], color='#aa23ff', edgecolor='k', width=0.10, label="Mask-RCNN")
            ax.bar(X + 0.30, stats[i, 3, :], color='#fe46a5', edgecolor='k', width=0.10, label="TResUnet+")
            ax.bar(X + 0.40, stats[i, 4, :], color='k', edgecolor='k', width=0.10, label="MCA-RUnet++")
            plt.xticks(X + 0.20, ('BEST', 'WORST', 'MEAN', 'MEDIAN', 'STD'))
            plt.xlabel('Statisticsal Analysis')
            plt.ylabel(Terms[i - 4])
            plt.legend(loc='upper center', bbox_to_anchor=(0.5, 1.15),
                       ncol=3, fancybox=True, shadow=True)
            path = "./Results/Segmentation_%s_Dataset_%s_met.png" % (Terms[i - 4], n+1)
            plt.savefig(path)
            fig = pylab.gcf()
            fig.canvas.manager.set_window_title('Statisticsal Analysis vs ' + Terms[i - 4])
            plt.show()


def Segmentation_Images():
    for n in range(no_of_dataset):
        Original = np.load('Images_' + str(n + 1) + '.npy', allow_pickle=True)
        Labels = np.load('Ground_Truth_' + str(n + 1) + '.npy', allow_pickle=True)
        segmented = np.load('Seg_img_' + str(n + 1) + '.npy', allow_pickle=True)
        Images_1 = [16, 25, 26, 28, 37, 42,]
        Images_2 = [17, 18, 19, 27, 32, 42]
        Images = [Images_1, Images_2]
        for i in range(5):  # len(Images[n])
            print(i, len(Images[n]), Images[n][i])
            Orig = Original[Images[n][i]]
            Label = Labels[Images[n][i]]
            Seg_1 = segmented[Images[n][i]]
            for j in range(1):
                Orig_1 = Seg_1[j]
                Orig_2 = Seg_1[j + 1]
                Orig_3 = Seg_1[j + 2]
                Orig_4 = Seg_1[j + 3]
                Orig_5 = Seg_1[j + 4]
                plt.suptitle('Segmented Images from Dataset', fontsize=20)

                plt.subplot(2, 3, 1).axis('off')
                plt.imshow(Orig)
                plt.title('Orignal', fontsize=10)

                plt.subplot(2, 3, 2).axis('off')
                plt.imshow(Orig_1)
                plt.title('UNET', fontsize=10)

                plt.subplot(2, 3, 3).axis('off')
                plt.imshow(Orig_2)
                plt.title('RESUNET', fontsize=10)

                plt.subplot(2, 3, 4).axis('off')
                plt.imshow(Orig_3)
                plt.title('Mask-RCNN ', fontsize=10)

                plt.subplot(2, 3, 5).axis('off')
                plt.imshow(Orig_4)
                plt.title('TResUnet+', fontsize=10)

                plt.subplot(2, 3, 6).axis('off')
                plt.imshow(Orig_5)
                plt.title('MCA-RUnet++', fontsize=10)
                plt.show()

                cv.imwrite('./Results/Image_results/Dataset_' + str(n + 1) + '_Original_image_' + str(i + 1) + '.png',
                           Orig)
                cv.imwrite('./Results/Image_results/Dataset_' + str(n + 1) + '_segm_img_UNET_' + str(i + 1) + '.png',
                           Orig_1)
                cv.imwrite('./Results/Image_results/Dataset_' + str(n + 1) + '_segm_img_RESUNET_' + str(i + 1) + '.png',
                           Orig_2)
                cv.imwrite(
                    './Results/Image_results/Dataset_' + str(n + 1) + '_segm_img_Mask-RCNN_' + str(i + 1) + '.png',
                    Orig_3)
                cv.imwrite(
                    './Results/Image_results/Dataset_' + str(n + 1) + '_segm_img_TResUnet+_' + str(i + 1) + '.png',
                    Orig_4)
                cv.imwrite(
                    './Results/Image_results/Dataset_' + str(n + 1) + '_segm_img_PROPOSED_' + str(i + 1) + '.png',
                    Orig_5)
                cv.imwrite(
                    './Results/Image_results/Dataset_' + str(n + 1) + '_Ground_Truth_' + str(i + 1) + '.png',
                    Label)


def Sample_images():
     for n in range(no_of_dataset):
        Images = np.load('Images_'+str(n+1)+'.npy', allow_pickle=True)
        Target = np.load('Targets_'+str(n+1)+'.npy', allow_pickle=True)
        targ = Target
        class_indices = {}
        for class_label in np.unique(targ):
            indices = np.where(targ == class_label)[0]
            class_indices[class_label] = indices
        for class_label, indices in class_indices.items():
            if n == 0:
                labels = ['NORMAL', 'PNEUMONIA']
            elif n == 1:
                labels = ['Normal', 'Tuberculosis']
            for i in range(5, 10):
                print(i - 4)
                Image = Images[indices[-i]]
                cv.imwrite('./Results/Sample_Images/Dataset_'+str(n+1)+'_' + str(labels[class_label]) + '_image_' + str(i - 4) + '.png', Image)


if __name__ == '__main__':
    plot_conv()
    ROC_curve()
    Plot_Kfold()
    Plot_batchsize()
    plot_results_Seg()
    Segmentation_Images()
    Sample_images()
