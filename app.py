# 若直接執行本程式，程式會將子目錄中的BMP檔案重新命名並搬出資料夾，對每個BMP圖檔數值化解析，並輸出解析圖
# 需要NSS的檔案是LOT@slot@datetime@300RXM06@EDL_2，沒有_2的不適用
# 若不須重解壓縮，新命名及搬運的功能，則by pass "decompress()"這個function即可

from __future__ import annotations

import os
import shutil
import zipfile
import tempfile
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import scipy.signal
import streamlit as st
import plotly.graph_objects as go
import py7zr
import gc
from io import BytesIO
from pathlib import Path


# 功能: 讀取指定的excel，並將欄寬自動最佳化 (Automatically adjust column widths in Excel)
# 使用方式: 先指定name_of_wb為想要自動化的workbook檔案名稱
# def auto_fit(name_of_wb=''):  # Input: Excel file name
#     if name_of_wb != '':
#         from openpyxl import load_workbook
#         from openpyxl.utils import get_column_letter
#
#         # 讀取已經存在的特定檔案
#         wb = load_workbook(name_of_wb)  # ()裡面是完整的檔案名稱
#         # 對每個分頁做auto_fit
#         for i in wb.sheetnames:
#             ws = wb[i]
#             # auto_fit:
#             for letter_num in range(1, ws.max_column + 1):
#                 max_width = 0
#                 letter = get_column_letter(letter_num)  # 數字轉A, B, C.....AA, AB, AC......
#                 for row_number in range(1, ws.max_row + 1):
#                     # 用try避免讀到空白時跳error卡住
#                     try:  # 取特定欄位A1的值，要寫ws['A1'].value，依此類推
#                         if len(ws[
#                                    f'{letter}{row_number}'].value) > max_width:  # update max_width if the length of cell value is longer than current max_width
#                             max_width = len(ws[f'{letter}{row_number}'].value)
#                     except:
#                         pass
#                 ws.column_dimensions[letter].width = (max_width + 2) * 1.2
#         wb.save(name_of_wb)


def moving_average(x, w):
    """
    Input:
        x: 1D array
        w: window size (integer)
    """
    return np.convolve(x, np.ones(w), 'valid') / w


def rolling_window(a, window):
    """
    Input:
        a: 1D array
        window: window size (integer)
    """
    shape = a.shape[:-1] + (a.shape[-1] - window + 1, window)
    strides = a.strides + (a.strides[-1],)
    return np.lib.stride_tricks.as_strided(a, shape=shape, strides=strides)


def find_nonblack(npy1d, threshold):
    """
    Input:
        npy1d: 1D array
        threshold: value to compare against (integer)
    Output:
        index (int) of the first element >= threshold, or -1 if none
    """
    # peaks = scipy.signal.find_peaks_cwt(npy1d,10)
    # #plt.plot(col)
    # #plt.plot(peaks ,col[peaks],'o')
    # #plt.show()
    # for p in peaks:
    #     if npy1d[p]>=threshold:
    #         res=p
    #         break
    # return res

    mask = npy1d >= threshold
    if not mask.any():
        return -1
    idx = int(mask.argmax())
    return idx if mask[idx] else -1


def convert_nss_rawimage(img_file):
    # img_file='.\\P1276BM\\mjl\\1-9 (SILTRONIC-WF)_EDU_0.bmp'
    img_v = cv2.imread(img_file, cv2.IMREAD_GRAYSCALE)
    # print(img_v.shape)

    if img_v.shape[0] == 384000 and img_v.shape[1] == 512:
        col_u = img_v[:, 5]  # detection upper notch white spot
        col_l = img_v[:, 507]  # detection lower notch white spot
        res_u = 0
        res_l = 0

        for x, val in enumerate(col_u):
            if val >= 254:
                res_u = x
                break
        for x, val in enumerate(col_l):
            if val >= 254:
                res_l = x
                break

        res = np.max([res_u, res_l])  # upper or lower

        if res > 0:
            end_1 = int((img_v.shape[0] - res) / 1038) - 2
            top_1 = (359 - end_1 + 1)
            img_1 = img_v[res:res + end_1 * 1038, :]
            img_2 = img_v[res - top_1 * 1038:res, :]

            img_v1 = cv2.vconcat([img_1, img_2])
            # print(img_v1.shape)
            for i in range(0, 360):
                # cv2.line(img_v1, (0,i*1038), (45,i*1038), (255, 255, 255), 3)
                # cv2.putText(img_v1, str(i), (10,i*1038+30), cv2.FONT_HERSHEY_SIMPLEX,  1, (255, 255, 255), 1, cv2.LINE_AA)

                cv2.line(img_v1, (img_v1.shape[1] - 45, i * 1038), (img_v1.shape[1], i * 1038), (255, 255, 255), 3)
                cv2.putText(img_v1, str(i), (img_v1.shape[1] - 60, i * 1038 + 30), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            (255, 255, 255), 1, cv2.LINE_AA)

            img_v1 = cv2.rotate(img_v1, cv2.ROTATE_90_CLOCKWISE)
            img_v1 = cv2.flip(img_v1, 1)  # flip left-right
            # cv2.imwrite('.\\P1276BM\\mjl\\test.png', img_v1)
            return img_v1
        else:
            print("Can't find the notch.")
            return np.array([])
    else:
        print("Invalid Image.")
        return np.array([])


def turning_points(array):
    ''' turning_points(array) -> min_indices, max_indices
    Finds the turning points within an 1D array and returns the indices of the minimum and 
    maximum turning points in two separate lists.
    '''
    idx_max, idx_min = [], []
    if (len(array) < 3):
        return idx_min, idx_max

    NEUTRAL, RISING, FALLING = range(3)

    def get_state(a, b):
        if a < b: return RISING
        if a > b: return FALLING
        return NEUTRAL

    ps = get_state(array[0], array[1])
    begin = 1
    for i in range(2, len(array)):
        s = get_state(array[i - 1], array[i])
        if s != NEUTRAL:
            if ps != NEUTRAL and ps != s:
                if s == FALLING:
                    idx_max.append((begin + i - 1) // 2)
                else:
                    idx_min.append((begin + i - 1) // 2)
            begin = i
            ps = s
    return idx_min, idx_max


def process_bmp(bmpfile):
    """
    Input:
        bmpfile
    Output:
        Wafer image
        Charts (.jpg)
        CSV data (currently commented out)
        Summary list of numerical results
    """
    # print(bmpfile)
    f = bmpfile
    nss_img_path = os.path.dirname(bmpfile) + '/'
    img_file = bmpfile  # './/P1276BM//' + f + '.png'
    img_v = convert_nss_rawimage(img_file) # image_v.shape -> (rows, columns) = (height, width); convert_nss_rawimage() rotates wafer edge image 90 degrees
    if img_v is None or img_v.size == 0:
        print('Invalid NSS bmp file...!')
        return []

    # print(nss_img_path + os.path.basename(bmpfile)[:-4])
    # row stdev 1038
    # mv_sdev_window_0=5 #519 short wave
    mv_sdev_window_1 = 1038  # 519 long wave
    if img_v.shape[1] < (360 * mv_sdev_window_1): # ensure image is 360 degrees wide; one degree corresponds to 1038 columns
        print('Invalid NSS bmp file...!')
        return []
    else:
        # detect wafer position by samping all rows from specified columns
        col1 = img_v[:, 5000]
        col2 = img_v[:, 5500]
        col3 = img_v[:, 10000]
        col4 = img_v[:, 10500]
        col5 = img_v[:, 20000]
        col6 = img_v[:, 21000]
        th_ = 50 # pixel intensity >= 50 is considered non-black
        # scan and find where wafer's edge starts:
        res1 = find_nonblack(col1, th_)
        res2 = find_nonblack(col2, th_)
        res3 = find_nonblack(col3, th_)
        res4 = find_nonblack(col4, th_)
        res5 = find_nonblack(col5, th_)
        res6 = find_nonblack(col6, th_)
        candidates = [res1, res2, res3, res4, res5, res6]
        candidates = [r for r in candidates if r is not None and r >= 0]
        if not candidates:
            print('Invalid NSS bmp file...!')
            return []
        res = int(np.min(candidates))        # range of interest:
        c1 = res + 10
        c2 = res + 230
        # img_v0=img_v[c1:c2,10000:10500]
        # plt.imshow(img_v0,cmap=plt.cm.gray)
        # plt.show()
        # plt.clf()

        # column stdev
        roi = img_v[c1:c2, :].astype(np.float32)
        a0_0 = np.max(roi, axis=0) - np.min(roi, axis=0) # for each column (angle), compute (max-min) over the rows within range of interest
        a0_1 = np.std(roi, axis=0) # for each column (angle), compute standard deviation over the rows within range of interest
        x = np.arange(0, a0_1.shape[0])

        # a01_0=a0_0-np.mean(a0_0)  #1038
        a01_0 = a0_0 - np.min(a0_0[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3])  # 1038
        a01_1 = np.std(rolling_window(a0_1, mv_sdev_window_1), 1) ** 2  # 1038
        # angles
        ax_0 = x / mv_sdev_window_1  # 1038
        ax_1 = moving_average(x / mv_sdev_window_1, mv_sdev_window_1)  # 1038

        # Ra & Q95
        a02_0 = a01_0[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3]
        a02_1 = a01_1[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3]

        Ra_0 = np.sum(np.abs(a02_0)) / a02_0.shape[0]
        Q99_0 = np.percentile(a02_0, 99, axis=0)
        Q90_0 = np.percentile(a02_0, 90, axis=0)
        Q50_0 = np.percentile(a02_0, 50, axis=0)

        Ra_1 = np.sum(np.abs(a02_1)) / a02_1.shape[0]
        Q99_1 = np.percentile(a02_1, 99, axis=0)
        Q90_1 = np.percentile(a02_1, 90, axis=0)
        Q50_1 = np.percentile(a02_1, 50, axis=0)

        # rpt.append([img_file,Ra_0,Q50_0,Q90_0,Q99_0,Ra_1,Q50_1,Q90_1,Q99_1])

        # 360 ra
        rpt_360 = []
        for i in range(3, 358):
            a_0 = a01_0[mv_sdev_window_1 * i:mv_sdev_window_1 * (i + 1)]
            a_1 = a01_1[mv_sdev_window_1 * i:mv_sdev_window_1 * (i + 1)]

            a_0_98 = np.percentile(a_0, 98, axis=0)
            ra_0 = np.mean(a_0_98)
            ra_1 = np.sum(np.abs(a_1)) / a_1.shape[0]
            rpt_360.append([i, ra_0, ra_1])

        # find peaks
        a_360_x = np.array(rpt_360)[:, 0]
        a_360_y0 = np.array(rpt_360)[:, 1] # y-axis for raw Ra
        a_360_y1 = np.array(rpt_360)[:, 2] # y-axis for moving average
        idx_min0, idx_max0 = turning_points(a_360_y0)
        idx_min1, idx_max1 = turning_points(a_360_y1)
        rpt_360_peaks0 = []
        rpt_360_peaks1 = []

        for i in idx_max0:
            rpt_360_peaks0.append([a_360_x[i], a_360_y0[i]])
        for i in idx_max1:
            rpt_360_peaks1.append([a_360_x[i], a_360_y1[i]])

        arr0 = np.array(rpt_360_peaks0)
        arr1 = np.array(rpt_360_peaks1)
        a_360_peaks0 = arr0[arr0[:, 1].argsort()]
        a_360_peaks1 = arr1[arr1[:, 1].argsort()]

        # Plot by deg chart and save plot as <basename>_360chart.jpg
        plt.figure(figsize=(8, 6))
        plt.title('NSS EDGE Image Quality Ra by Deg')
        # plot two lines on the same axes
        plt.plot(a_360_x, a_360_y0, label=os.path.basename(img_file) + '(Raw)')
        plt.plot(a_360_x, a_360_y1, label=os.path.basename(img_file) + '(Moving Avg/Original Ra)')

        # mark top peaks in raw
        plt.scatter(a_360_peaks0[-10:, 0], a_360_peaks0[-10:, 1], facecolors='none', edgecolors='r') # 10 highest peaks
        plt.scatter(a_360_peaks0[-20:-10, 0], a_360_peaks0[-20:-10, 1], facecolors='none', edgecolors='g') # next 10 peaks

        # mark top peaks in moving average
        plt.scatter(a_360_peaks1[-10:, 0], a_360_peaks1[-10:, 1], facecolors='none', edgecolors='r') # 10 highest peaks
        plt.scatter(a_360_peaks1[-20:-10, 0], a_360_peaks1[-20:-10, 1], facecolors='none', edgecolors='g') # next 10 peaks

        plt.ylim(0, 150)
        plt.xticks(np.arange(0, 360, 10.0))
        plt.xticks(rotation=90, ha='left')
        plt.xlabel('Angle NotchDown CW')
        plt.legend()
        plt.savefig(nss_img_path + os.path.basename(f)[:-4] + '_360chart.jpg')
        plt.close()
        # plt.show()
        # plt.clf()

        # excluded notch before 2500 and last 2500 pixels
        # =================================================朱sir原始檔案中有輸出，但分析時基本上用不到，故先mark掉，要用時打開就好
  
        # plt.figure(figsize=(8,4))
        # plt.title('NSS EDGE Image Quality Ra_raw=' + str(round(Ra_0,2))+ 'Ra_mv=' + str(round(Ra_1,2)) )
        # plt.plot(ax_0[mv_sdev_window_1*3:mv_sdev_window_1*-2],a01_0[mv_sdev_window_1*3:mv_sdev_window_1*-2],label=os.path.basename(img_file) + '(raw)')
        # plt.plot(ax_1[mv_sdev_window_1*3:mv_sdev_window_1*-2],a01_1[mv_sdev_window_1*3:mv_sdev_window_1*-2],label=os.path.basename(img_file) + '(Moving Avg/Original Ra)')
        # plt.ylim(0,150)
        # plt.xlabel('Angle NotchDown CW')
        # plt.xticks(np.arange(0, 360, 10.0))
        # plt.xticks(rotation=90, ha='left')
        # plt.legend()
        # plt.savefig(nss_img_path + os.path.basename(f)[:-4] + '_chart.jpg')
        # #plt.show()
        # plt.clf()
        # plt.close()

        # =================================================朱sir原始檔案中有輸出，但分析時基本上用不到，故先mark掉，要用時打開就好

        # 朱sir原始檔案中有輸出每片wafer的csv檔案，但分析時基本上用不到，故先mark掉，要用時打開就好
        # ===================================================================================================================
  
        #export to save csv files
        # np.savetxt(nss_img_path + os.path.basename(f)[:-4] + '_raw_peaks.csv',a_360_peaks0, fmt='%1.3f',delimiter=',')
        # np.savetxt(nss_img_path + os.path.basename(f)[:-4] + '_mv_peaks.csv',a_360_peaks1, fmt='%1.3f',delimiter=',')
        # np.savetxt(nss_img_path + os.path.basename(f)[:-4] + '_360.csv',np.array(rpt_360), fmt='%1.3f',delimiter=',')
        #np.savetxt(nss_img_path + os.path.basename(f)[:-4] + '.csv',a01, fmt='%1.3f',delimiter=',')

        # ===================================================================================================================

        # save images
        # for i in np.arange(mv_sdev_window_1 * 3, a0_1.shape[0] - mv_sdev_window_1 * 3): # loop through each pixel column across the wafer image, excluding 3 degrees on each side
        #     x0 = int(i)  # +519
        #     x1 = int(i + 1)  # +519
        #     y0 = int(a01_0[i] / 100 * 200)
        #     y1 = int(a01_0[i + 1] / 100 * 200)
        #
        #     x2 = int(i) + int(mv_sdev_window_1 / 2)
        #     x3 = int(i + 1) + int(mv_sdev_window_1 / 2)
        #     y2 = int(a01_1[i] / 100 * 200)
        #     y3 = int(a01_1[i + 1] / 100 * 200)
        #     cv2.line(img_v, (x0, img_v.shape[0] - y0 - 10), (x1, img_v.shape[0] - y1 - 10), (255, 255, 255), 1)
        #     cv2.line(img_v, (x2, img_v.shape[0] - y2 - 10), (x3, img_v.shape[0] - y3 - 10), (255, 255, 255), 2)
            # print(nss_img_path + os.path.basename(f)[:-4] + '.png')

        # Vectorized drawing should be faster than the block of code above
        i_start = mv_sdev_window_1 * 3
        i_end = a0_1.shape[0] - mv_sdev_window_1 * 3
        x0 = np.arange(i_start, i_end, dtype=np.int32)
        x2 = x0 + int(mv_sdev_window_1 / 2)  # shift x for moving-average curve

        # Raw
        y0 = (a01_0[i_start:i_end] / 100.0 * 200.0).astype(np.float32)
        y0 = np.clip((img_v.shape[0] - y0 - 10), 0, img_v.shape[0] - 1).astype(np.int32)
        # Moving average
        y2 = (a01_1[i_start:i_end] / 100.0 * 200.0).astype(np.float32)
        y2 = np.clip((img_v.shape[0] - y2 - 10), 0, img_v.shape[0] - 1).astype(np.int32)
        pts_raw = np.stack([x0, y0], axis=1).reshape(-1, 1, 2).astype(np.int32)
        pts_mv = np.stack([x2, y2], axis=1).reshape(-1, 1, 2).astype(np.int32)
        # Draw lines
        cv2.polylines(img_v, [pts_raw], isClosed=False, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
        cv2.polylines(img_v, [pts_mv], isClosed=False, color=(255, 255, 255), thickness=2, lineType=cv2.LINE_AA)



        # save whole wafer image
        cv2.imwrite(nss_img_path + os.path.basename(f)[:-4] + '.png', img_v)

        # crop image for top 20 peaks
        tmp_dir = os.path.dirname(f) + '/' + os.path.basename(f)[:-4]
        if not os.path.isdir(tmp_dir):
            os.mkdir(tmp_dir)
        for i in a_360_peaks0[-20:, 0]:
            img_v0 = img_v[:, int((i - 0.3) * mv_sdev_window_1):int((i + 1.6) * mv_sdev_window_1)]
            cv2.imwrite(tmp_dir + '/' + str(int(i)) + '.png', img_v0)
        for i in a_360_peaks1[-20:, 0]:
            if not os.path.isfile(tmp_dir + '/' + str(int(i)) + '.png'):
                img_v0 = img_v[:, int((i - 0.3) * mv_sdev_window_1):int((i + 1.6) * mv_sdev_window_1)]
                cv2.imwrite(tmp_dir + '/' + str(int(i)) + '.png', img_v0)

        return [img_file, Ra_0, Q50_0, Q90_0, Q99_0, Ra_1, Q50_1, Q90_1, Q99_1]
        # else:
    #    print('Execption...')
    #    return []


# def decompress():
#     # 獲取當前目錄
#     mypath = os.path.dirname(os.path.realpath(__file__))
#     list_of_all_file = []
#     # 遞迴列出所有7z檔案的絕對路徑
#     for root, dirs, files in os.walk(mypath):
#         for f in files:
#             if f.find('.7z') != -1:
#                 fullpath = os.path.join(root, f)
#                 list_of_all_file.append(fullpath)
#
#                 # 依序解壓縮並開一個資料夾存BMP檔案，資料夾檔案名稱為lot+slot位置，檔案名稱為lot+slot位置
#     for i in list_of_all_file:
#         position = i.index('@')
#         waferid = i[position - 9:position] + i[position + 1:position + 3]
#         os.mkdir(waferid)  # 建立資料夾
#         archive = py7zr.SevenZipFile(i, mode='r')  # 讀取7z檔案
#         archive.extractall(path=mypath + '/' + waferid)  # 把讀到的檔案存在新建的資料夾中
#         archive.close()
#         list_of_all_bmp = []
#         # 列出資料夾內bmp檔案的絕對路徑
#         for root, dirs, files in os.walk(mypath + '/' + waferid):
#             for f in files:
#                 if f.find('.bmp') != -1:
#                     fullpath = os.path.join(root, f)
#                     list_of_all_bmp.append(fullpath)
#         # 重新命名bmp檔案
#         for j in list_of_all_bmp:
#             old_file = j
#             new_file = os.path.join(os.path.dirname(j), waferid + '.bmp')
#             os.rename(old_file, new_file)
#     # 再次遞迴列出所有bmp檔案的絕對路徑
#     list_of_all_file = []
#     for root, dirs, files in os.walk(mypath):
#         for f in files:
#             if f.find('.bmp') != -1:
#                 fullpath = os.path.join(root, f)
#                 list_of_all_file.append(fullpath)
#     # 移動所有bmp檔案
#     for i in list_of_all_file:
#         file_source = i
#         file_destination = mypath
#         shutil.move(file_source, file_destination)


# def rename_move_rawdata():
#     # 獲取當前目錄
#     mypath = os.path.dirname(os.path.realpath(__file__))
#     list_of_all_file = []
#     # 遞迴列出所有bmp檔案的絕對路徑
#     for root, dirs, files in os.walk(mypath):
#         for f in files:
#             if f.find('.bmp') != -1:
#                 fullpath = os.path.join(root, f)
#                 list_of_all_file.append(fullpath)
#     # 重新命名所有bmp檔案
#     for i in list_of_all_file:
#         position = i.index('@')
#         waferid = i[position - 9:position] + i[position + 1:position + 3]
#         old_file = i
#         new_file = os.path.join(os.path.dirname(i), waferid + '.bmp')
#         os.rename(old_file, new_file)
#     # 再次遞迴列出所有bmp檔案的絕對路徑
#     list_of_all_file = []
#     for root, dirs, files in os.walk(mypath):
#         for f in files:
#             if f.find('.bmp') != -1:
#                 fullpath = os.path.join(root, f)
#                 list_of_all_file.append(fullpath)
#     # 移動所有bmp檔案
#     for i in list_of_all_file:
#         file_source = i
#         file_destination = mypath
#         shutil.move(file_source, file_destination)


def plot_chart(bmpfile):
    import base64
    import streamlit.components.v1 as components
    f = bmpfile
    nss_img_path = os.path.dirname(bmpfile) + '/'
    img_file = bmpfile  # './/P1276BM//' + f + '.png'
    img_v = convert_nss_rawimage(img_file) # image_v.shape -> (rows, columns) = (height, width); convert_nss_rawimage() rotates wafer edge image 90 degrees
    if img_v is None or img_v.size == 0:
        print('Invalid NSS bmp file...!')
        return []

    # row stdev 1038
    # mv_sdev_window_0=5 #519 short wave
    mv_sdev_window_1 = 1038  # 519 long wave
    if img_v.shape[1] < (360 * mv_sdev_window_1): # ensure image is 360 degrees wide; one degree corresponds to 1038 columns
        print('Invalid NSS bmp file...!')
        return []
    else:
        # detect wafer position by samping all rows from specified columns
        col1 = img_v[:, 5000]
        col2 = img_v[:, 5500]
        col3 = img_v[:, 10000]
        col4 = img_v[:, 10500]
        col5 = img_v[:, 20000]
        col6 = img_v[:, 21000]
        th_ = 50 # pixel intensity >= 50 is considered non-black
        # scan and find where wafer's edge starts:
        res1 = find_nonblack(col1, th_)
        res2 = find_nonblack(col2, th_)
        res3 = find_nonblack(col3, th_)
        res4 = find_nonblack(col4, th_)
        res5 = find_nonblack(col5, th_)
        res6 = find_nonblack(col6, th_)
        candidates = [res1, res2, res3, res4, res5, res6]
        candidates = [r for r in candidates if r is not None and r >= 0]
        if not candidates:
            print('Invalid NSS bmp file...!')
            return []
        res = int(np.min(candidates))
        # range of interest:
        c1 = res + 10
        c2 = res + 230

       # column stdev
        roi = img_v[c1:c2, :].astype(np.float32)
        a0_0 = np.max(roi, axis=0) - np.min(roi, axis=0) # for each column (angle), compute (max-min) over the rows within range of interest
        a0_1 = np.std(roi, axis=0) # for each column (angle), compute standard deviation over the rows within range of interest
        x = np.arange(0, a0_1.shape[0])

        # a01_0=a0_0-np.mean(a0_0)  #1038
        a01_0 = a0_0 - np.min(a0_0[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3])  # 1038
        a01_1 = np.std(rolling_window(a0_1, mv_sdev_window_1), 1) ** 2  # 1038
        # angles
        ax_0 = x / mv_sdev_window_1  # 1038
        ax_1 = moving_average(x / mv_sdev_window_1, mv_sdev_window_1)  # 1038

        # Ra & Q95
        a02_0 = a01_0[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3]
        a02_1 = a01_1[mv_sdev_window_1 * 3:mv_sdev_window_1 * -3]

        Ra_0 = np.sum(np.abs(a02_0)) / a02_0.shape[0]
        Q99_0 = np.percentile(a02_0, 99, axis=0)
        Q90_0 = np.percentile(a02_0, 90, axis=0)
        Q50_0 = np.percentile(a02_0, 50, axis=0)

        Ra_1 = np.sum(np.abs(a02_1)) / a02_1.shape[0]
        Q99_1 = np.percentile(a02_1, 99, axis=0)
        Q90_1 = np.percentile(a02_1, 90, axis=0)
        Q50_1 = np.percentile(a02_1, 50, axis=0)

        # rpt.append([img_file,Ra_0,Q50_0,Q90_0,Q99_0,Ra_1,Q50_1,Q90_1,Q99_1])

        # 360 ra
        rpt_360 = []
        for i in range(3, 358):
            a_0 = a01_0[mv_sdev_window_1 * i:mv_sdev_window_1 * (i + 1)]
            a_1 = a01_1[mv_sdev_window_1 * i:mv_sdev_window_1 * (i + 1)]

            a_0_98 = np.percentile(a_0, 98, axis=0)
            ra_0 = np.mean(a_0_98)
            ra_1 = np.sum(np.abs(a_1)) / a_1.shape[0]
            rpt_360.append([i, ra_0, ra_1])

        # find peaks
        a_360_x = np.array(rpt_360)[:, 0]
        a_360_y0 = np.array(rpt_360)[:, 1] # y-axis for raw Ra
        a_360_y1 = np.array(rpt_360)[:, 2] # y-axis for moving average
        idx_min0, idx_max0 = turning_points(a_360_y0)
        idx_min1, idx_max1 = turning_points(a_360_y1)
        rpt_360_peaks0 = []
        rpt_360_peaks1 = []

        for i in idx_max0:
            rpt_360_peaks0.append([a_360_x[i], a_360_y0[i]])
        for i in idx_max1:
            rpt_360_peaks1.append([a_360_x[i], a_360_y1[i]])

        arr0 = np.array(rpt_360_peaks0)
        arr1 = np.array(rpt_360_peaks1)
        a_360_peaks0 = arr0[arr0[:, 1].argsort()]
        a_360_peaks1 = arr1[arr1[:, 1].argsort()]

        # for i in np.arange(mv_sdev_window_1 * 3, a0_1.shape[0] - mv_sdev_window_1 * 3): # loop through each pixel column across the wafer image, excluding 3 degrees on each side
        #     x0 = int(i)  # +519
        #     x1 = int(i + 1)  # +519
        #     y0 = int(a01_0[i] / 100 * 200)
        #     y1 = int(a01_0[i + 1] / 100 * 200)
        #
        #     x2 = int(i) + int(mv_sdev_window_1 / 2)
        #     x3 = int(i + 1) + int(mv_sdev_window_1 / 2)
        #     y2 = int(a01_1[i] / 100 * 200)
        #     y3 = int(a01_1[i + 1] / 100 * 200)
        #     cv2.line(img_v, (x0, img_v.shape[0] - y0 - 10), (x1, img_v.shape[0] - y1 - 10), (255, 255, 255), 1)
        #     cv2.line(img_v, (x2, img_v.shape[0] - y2 - 10), (x3, img_v.shape[0] - y3 - 10), (255, 255, 255), 2)

        # Vectorized drawing should be faster than the block of code above
        i_start = mv_sdev_window_1 * 3
        i_end = a0_1.shape[0] - mv_sdev_window_1 * 3
        x0 = np.arange(i_start, i_end, dtype=np.int32)
        x2 = x0 + int(mv_sdev_window_1 / 2)  # moving average curve slightly shifted horizontally

        # Raw
        y0 = (a01_0[i_start:i_end] / 100.0 * 200.0).astype(np.float32)
        y0 = np.clip((img_v.shape[0] - y0 - 10), 0, img_v.shape[0] - 1).astype(np.int32)
        # Moving average
        y2 = (a01_1[i_start:i_end] / 100.0 * 200.0).astype(np.float32)
        y2 = np.clip((img_v.shape[0] - y2 - 10), 0, img_v.shape[0] - 1).astype(np.int32)
        pts_raw = np.stack([x0, y0], axis=1).reshape(-1, 1, 2).astype(np.int32)
        pts_mv = np.stack([x2, y2], axis=1).reshape(-1, 1, 2).astype(np.int32)
        # Draw lines
        cv2.polylines(img_v, [pts_raw], isClosed=False, color=(255, 255, 255), thickness=1, lineType=cv2.LINE_AA)
        cv2.polylines(img_v, [pts_mv], isClosed=False, color=(255, 255, 255), thickness=2, lineType=cv2.LINE_AA)



    if len(img_v.shape) == 2: # if image is 2D or not, convert to RGB format
        img_show = cv2.cvtColor(img_v, cv2.COLOR_GRAY2RGB)
    else:
        img_show = cv2.cvtColor(img_v, cv2.COLOR_BGR2RGB)

    img_height = 250
    h, w = img_show.shape[:2]
    scale = img_height / float(h)
    scaled_w, scaled_h = int(w*scale), int(img_height)
    img_disp = cv2.resize(img_show, (scaled_w, scaled_h), interpolation=cv2.INTER_AREA) # resize image using OpenCV

    # Ensure valid image memory format for encoding
    if img_disp.dtype != np.uint8: # image must be uint8 for OpenCV
        img_disp = np.clip(img_disp, 0, 255).astype(np.uint8)
    img_disp = np.ascontiguousarray(img_disp) # ensure the array is stored continuously in memory

    b64 = None

    # 1) Try OpenCV PNG
    try: # # imencode()  effectively convert image into a byte stream in a specified image format (png)
        ok, buf = cv2.imencode(".png", img_disp, [int(cv2.IMWRITE_PNG_COMPRESSION), 3]) # set compression level 0-9; 3 is moderate compression
        if ok:
            b64 = "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
            # buf.tobytes() converts compressed image to bytes
            # base64.b64encode(...).decode("ascii") converts those bytes to a Base64 ASCII string
            # "data:image/png;base64,..." prefix makes it usable directly in an HTML <img> tag
    except Exception:
        b64 = None

    # # 2) Fallback: Try OpenCV JPEG
    # if b64 is None:
        # try:
            # ok, buf = cv2.imencode(".jpg", img_disp, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            # if ok:
                # b64 = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")
        # except Exception:
            # b64 = None

    # # 3) Fallback: Try Pillow with LOAD_TRUNCATED_IMAGES
    # if b64 is None:
        # try:
            # from PIL import Image, ImageFile
            # ImageFile.LOAD_TRUNCATED_IMAGES = True
            # import io
            # pil_img = Image.fromarray(img_disp)
            # bio = io.BytesIO()
            # pil_img.save(bio, format="PNG", optimize=True)
            # b64 = "data:image/png;base64," + base64.b64encode(bio.getvalue()).decode("ascii")
        # except Exception as e:
            # # As a last resort, let Streamlit render the image directly (no HTML scroll)
            # st.image(img_disp, caption=os.path.basename(f), use_container_width=True)
            # st.info(f"Displayed via Streamlit fallback (encoder error: {e})")
            # b64 = None

    if b64 is not None: # horizontally scrollable wafer image
        html = f"""
        <div style="border:1px solid #ddd; overflow-x:auto; overflow-y:hidden; white-space:nowrap; width:100%; background:#111; ">
            <img src="{b64}"style="display:inline-block; height:{scaled_h}px; image-rendering:auto;" draggable="false" />
        </div>
        """
        components.html(html, height=min(scaled_h + 24, 4000), scrolling=False)
    
    # st.image(img_show, caption=os.path.basename(f), width=int(img_show.shape[1]))

    fig = go.Figure()

    # Lines
    fig.add_trace(go.Scatter(x=a_360_x, y=a_360_y0, mode="lines", line=dict(color="blue", width=2), name=os.path.basename(img_file) + " (Raw)"))
    fig.add_trace(go.Scatter(x=a_360_x, y=a_360_y1, mode="lines", line=dict(color="orange", width=2), name=os.path.basename(img_file) + " (Moving Avg/Original Ra)"))

    # Peak (raw)
    if a_360_peaks0.size >= 20:
        # top 10 peaks
        fig.add_trace(go.Scatter(x=a_360_peaks0[-10:, 0], y=a_360_peaks0[-10:, 1],
                                 mode="markers",
                                 marker=dict(symbol="circle-open", size=15, line=dict(width=2), color="red"),
                                 name="Raw peak",
                                 showlegend=False))
        # next 10 peaks
        fig.add_trace(go.Scatter(x=a_360_peaks0[-20:-10, 0], y=a_360_peaks0[-20:-10, 1],
                                 mode="markers",
                                 marker=dict(symbol="circle-open", size=15, line=dict(width=2), color="green"),
                                 name="Raw peak",
                                 showlegend=False))

    # Peak (moving avg)
    if a_360_peaks1.size >= 20:
        # top 10
        fig.add_trace(go.Scatter(x=a_360_peaks1[-10:, 0], y=a_360_peaks1[-10:, 1],
                                 mode="markers",
                                 marker=dict(symbol="circle-open", size=15, line=dict(width=2), color="red"),
                                 name="MV peak",
                                 showlegend=False))
        # next 10
        fig.add_trace(go.Scatter(x=a_360_peaks1[-20:-10, 0], y=a_360_peaks1[-20:-10, 1],
                                 mode="markers",
                                 marker=dict(symbol="circle-open", size=15, line=dict(width=2), color="green"),
                                 name="MV peak",
                                 showlegend=False))

    fig.update_layout(title="NSS EDGE Image Quality Ra by Deg",
                      xaxis_title="Angle NotchDown CW",
                      yaxis_title=None,
                      yaxis=dict(showgrid=True, gridcolor="lightgray"),
                      xaxis=dict(tickmode="array", tickvals=list(range(0, 360, 10)), tickangle=-90),
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      height=650)

    st.plotly_chart(fig, use_container_width=True, config={"scrollZoom": True})

    return [img_file, Ra_0, Q50_0, Q90_0, Q99_0, Ra_1, Q50_1, Q90_1, Q99_1]


st.set_page_config(page_title="NSS Edge Roughness", layout="wide")
st.title("NSS Edge Roughness")

st.caption("Enter a file path or browse folders below")

network = [f"{d}:/".replace("/", os.sep) for d in ["H", "M", "Z"] if os.path.exists(f"{d}:/".replace("/", os.sep))]  # network drives limited to H:, M:, Z:

typed_path = st.text_input("Enter a file path", value=st.session_state.get("typed_path", ""), label_visibility="collapsed", placeholder="Enter a file path", key="typed_path")
path_override = None
if isinstance(typed_path, str) and typed_path.strip():
    tp = typed_path.strip().replace("/", os.sep) # replace / with \
    tp = os.path.normpath(tp) # remove redundant .. or / and normalize path

    drive, _ = os.path.splitdrive(tp) # extract drive
    if drive:
        drv = drive.rstrip(":").upper()
        drive_root = f"{drv}:{os.sep}"
        if os.path.exists(drive_root):
            st.session_state["selected_network"] = drive_root # auto-select the drive in `selected_network` selectbox based on user input

    try: # check if path include "EDL" or "EDU" as first folder, then auto-select
        after_drive = tp[len(drive + os.sep):] if drive else tp
        folder1 = after_drive.split(os.sep)[0] if after_drive else ""
        if folder1 in ("EDL", "EDU"):
            st.session_state["selected_folder"] = folder1
    except Exception:
        pass

    if os.path.isdir(tp):
        path_override = tp

path_selection = st.empty()
selected_network = st.selectbox("Select a shared drive", network, key="selected_network", label_visibility="collapsed", index=None, placeholder="Select a shared drive")
if not isinstance(selected_network, str):
    st.stop() # wait for user to select
ROOT = selected_network

if "previous_network" not in st.session_state:
    st.session_state["previous_network"] = None
if st.session_state["previous_network"] != selected_network:
    st.session_state["previous_network"] = selected_network
    st.session_state.pop("selected_folder", None)
    typed_steps = []
    typed_ptr = 0
    path_override = None

path_selection.markdown(f"`{ROOT}`")

selected_folder = False
if isinstance(selected_network, str) and selected_network.startswith(("M", "Z")): # M: and Z: drives contain raw data; cannot access H: drive through the host server
    selected_folder = st.selectbox("Select a bevel folder", ["EDL", "EDU"], key="selected_folder", label_visibility="collapsed", index=None, placeholder="Bevel")
    if not isinstance(selected_folder, str):
        st.stop()
    ROOT = os.path.join(selected_network, selected_folder)

typed_steps = [] # list of sequence of folder names
typed_zip = None # .zip file name if user typed the full file path
typed_ptr = 0 # index to keep track of how many files have been auto-navigated through

if path_override:
    if tp.lower().endswith(".zip") and os.path.isfile(tp): # if typed path ends with .zip and points to an existing file...
        typed_zip = os.path.basename(tp)  # .zip file name = the base name of the typed file path
        path_override = os.path.dirname(tp) #  path_override = parent folder (i.e., file path leading to .zip file)
    try:
        rel = os.path.relpath(path_override, ROOT) if ROOT else None # rel = relative path from ROOT (e.g., M:\EDL) to path_override (e.g., M:\EDL\2025-08\C\4300) -> rel becomes 2025-08\C\4300
        if rel and not rel.startswith(os.pardir): # if rel does not start with ".." meaning that it is inside ROOT...
            typed_steps = [p for p in rel.split(os.sep) if p] # then split the path into folder components using os.sep (/ or \)
        else: # if rel starts with ".." meaning that it is outside ROOT...
            typed_steps = [p for p in os.path.normpath(path_override).split(os.sep) if p] # then normalize and split the path
    except Exception:
        typed_steps = [p for p in os.path.normpath(path_override).split(os.sep) if p]

path_selection.markdown(f"`{ROOT}`")

selected_zip = False # for storing full path of the selected .zip file
if isinstance(ROOT, str):
    current_path = path_override or ROOT # current path starts from the path user typed; otherwise, start from ROOT
    level = 0 # index to keep track of how many files have been auto-navigated through
    while True: # Keep looping and go down each folder until a .zip file is found
        try:
            with os.scandir(current_path) as it: # Step 1. scan the directory, returning a sequence of DirEntry objects, each representing  a folder
                dirs = sorted([e.name for e in it if e.is_dir()]) # scan each DirEntry (e) in it and filter out files that are not folder; only directories are kept

                path_selection.markdown(f"`{current_path}`")

        except FileNotFoundError:
            st.error("Path not found.")
            st.stop()

        with os.scandir(current_path) as it: # Step 2. scan the directory again
            zips = sorted([e.name for e in it if e.is_file() and e.name.lower().endswith(".zip")]) # this time, collect .zip files

        if zips: # Step 3. if .zip files are found...
            if typed_zip and typed_zip in zips: # if user has typed file path and it exists in zips
                # Pre-fill selectbox value so it reflects the typed choice
                st.session_state[f"zip_select_{current_path}"] = typed_zip
                waferid = typed_zip

            else:
                waferid = st.selectbox("Select a **.zip** file. The .bmp file will be extracted.", zips, key=f"zip_select_{current_path}", index=None, placeholder="Select a .zip file")
                if not isinstance(waferid, str):
                    st.stop()
                path_selection.markdown(f"`{current_path}`")

            selected_zip = os.path.join(current_path, waferid)
            break  # done navigating; proceed to processing

        if len(dirs) == 0: # if no folders or .zip files are found
            st.error(f"No .zip files found under: {current_path}")
            st.stop()

        # "auto-skip" folder; if it only contains one folder, automatically proceed to the next folder so that user does not need to select the single folder
        if len(dirs) == 1: # if the current directory contains exactly 1 folder (dirs is a list of folder names)...
            only = dirs[0] # extract the only folder name from the list dirs
            current_path = os.path.join(current_path, only)
        else: # if the current directory contains multiple folders len(dirs) > 1...
            auto_choice = None
            if typed_ptr < len(typed_steps): # check if there are unprocessed folders from the typed path...
                candidate = typed_steps[typed_ptr]
                if candidate in dirs: # if the unprocessed folder exists in the list of folder names (dirs)...
                    st.session_state[f"dir_select_level_{level}"] = candidate
                    auto_choice = candidate
                    typed_ptr += 1  # advance to the next folder

            if auto_choice is None:
                selected_dir = st.selectbox("Select a folder", dirs, key=f"dir_select_level_{level}", label_visibility="collapsed", index=None, placeholder="Select a folder")
                if not isinstance(selected_dir, str):
                    st.stop()
            else:
                selected_dir = auto_choice

            current_path = os.path.join(current_path, selected_dir)
            level += 1

    if selected_zip:
        path_selection.markdown(f"`{selected_zip}`")

        process_clicked = st.button("Process", type="primary", key="process_selected_zip")

        if st.session_state.get("last_selected_zip") != selected_zip: # if user selects a new .zip file...
            st.session_state["zip_data"] = None
            st.session_state["zip_name"] = None
            st.session_state["last_selected_zip"] = selected_zip

        if process_clicked:
            st.session_state["zip_data"] = None
            st.session_state["zip_name"] = None

            with tempfile.TemporaryDirectory(prefix="nss_zip_") as workdir: # temporary working directory
                outdir = os.path.join(workdir, "outputs") # temporary subfolder "outputs" for storing csv
                os.makedirs(outdir, exist_ok=True)

                bmp_paths = [] # for full file path to .bmp image
                with zipfile.ZipFile(selected_zip) as zf: # open .zip file
                    for info in zf.infolist(): # iterate through a list of zipfile objects
                        if info.filename.lower().endswith(".bmp"): # if the file name ends with .bmp...
                            zf.extract(info, workdir)
                            bmp_paths.append(os.path.join(workdir, info.filename))
                if not bmp_paths:
                    st.error("No .bmp files found inside the .zip file.")
                    st.stop()

                rows = []
                try:
                    import concurrent.futures # for parallel processing

                    max_threads = min(4, os.cpu_count() or 1)  # limit to 4 threads max; os.cpu_count() gives the number of CPU cores

                    # Process in parallel: compute metrics and write files
                    with concurrent.futures.ThreadPoolExecutor(max_workers=max_threads) as ex: #up to max_threads threads will run tasks concurrently
                        futures = {ex.submit(process_bmp, b): b for b in bmp_paths} # submit one job per .bmp file
                        for fut in concurrent.futures.as_completed(futures): # allow results to be displayed as soon as a thread completes, even if others are still running
                            b = futures[fut]
                            try:
                                result = fut.result()
                                if result:
                                    rows.append(result)
                            except Exception as e:
                                st.warning(f"Failed on {os.path.basename(b)}: {e}")

                    # Plot charts sequentially in main thread (Streamlit + Plotly)
                    for bmp in bmp_paths:
                        try:
                            plot_chart(bmp)
                        except Exception as e:
                            st.warning(f"Failed on {os.path.basename(bmp)}: {e}")
                        finally:
                            gc.collect() # force garbage collection to free memory
                except Exception as _e:
                    # Fallback to sequential if parallel execution is not available in the environment
                    rows = []
                    for bmp in bmp_paths:
                        try:
                            result = process_bmp(bmp)
                            if result:
                                rows.append(result)
                            plot_chart(bmp)
                        except Exception as e:
                            st.warning(f"Failed on {os.path.basename(bmp)}: {e}")
                        finally:
                            gc.collect()
                if not rows:
                    st.error("Processing finished but no results were produced.")
                    st.stop()

                cols = ['filename', 'Ra_raw', 'RawQ50', 'RawQ90', 'RawQ99', 'Ra_mv', 'MvQ50', 'MvQ90', 'MvQ99']
                df = pd.DataFrame(rows, columns=cols)
                df['filename'] = df['filename'].apply(os.path.basename)

                summary_csv = os.path.join(outdir, f"{os.path.splitext(os.path.basename(bmp))[0]}_nss_summary.csv") # csv filename
                df.to_csv(summary_csv, index=False)
                # auto_fit(summary_xlsx)

                st.dataframe(df, use_container_width=True, hide_index=True)
                # st.session_state["last_df"] = df

                outputs = [] # for collecting generated outputs
                for bmp in bmp_paths:
                    basename = os.path.splitext(os.path.basename(bmp))[0]
                    folder = os.path.dirname(bmp)
                    annotated_img = os.path.join(folder, f"{basename}.png") # image filename
                    chart_jpg = os.path.join(folder, f"{basename}_360chart.jpg") # chart filename
                    if os.path.exists(annotated_img):
                        outputs.append(annotated_img)
                    if os.path.exists(chart_jpg):
                        outputs.append(chart_jpg)

                # Bundle all generated outputs into a downloadable .zip
                files = [summary_csv] + outputs
                zip_file = BytesIO()
                with zipfile.ZipFile(zip_file, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for b in files:
                        zf.write(b, arcname=os.path.basename(b))
                zip_file.seek(0)

                st.session_state["zip_data"] = zip_file.getvalue()
                st.session_state["zip_name"] = f"{os.path.splitext(os.path.basename(bmp))[0]}.zip" # downloadable .zip filename

        if "zip_data" in st.session_state and st.session_state["zip_data"] is not None:
            st.download_button("Download",
                               data=st.session_state["zip_data"],
                               file_name=st.session_state.get("zip_name"),
                               mime="application/zip",
                               key="download_outputs_zip",
                               help="The outputs will be saved in a zip file to the Downloads folder")

            st.success("Done processing. The outputs are ready for download.")
