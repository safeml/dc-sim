import numpy as np
import itertools
import os
import sys

def readfile(fileName):
        fileobj = open(fileName, "r") #opens the file in read mode
        words = fileobj.read().splitlines() #puts the file into an array
        fileobj.close()
        return words

if (len(sys.argv)-1 == 1):
    filename=sys.argv[1]
else:
    print("use with arguments : <file>")
    exit()

if not os.path.isfile(filename):
    print(filename," not found")
    exit()

with open(filename) as f:
    # txt = f.read()
    flows = []
    dates = []

    # for line in txt.split('\n'):
    for line in f.readlines():
        start = line.split(' ')[0]
        end = line.split(' ')[1]
        try:
            start = float(line.split(' ')[0])
            end = float(line.split(' ')[1])

            dates.append(start)
            dates.append(end)

            flows.append([start,end])
        except ValueError:
            print("non numeric value found in file: ",line)
            continue

    if not len(flows):
            print("no flows")
            exit()

    # print("flows: ",len(flows))
    # print(flows)

    dates = sorted(list(set(dates)))
    # print(dates)

    countMap = {}
    for d in dates:
         countMap[d] = 0

    for f in flows:
         start = f[0]
         end = f[1]
         idx_s = dates.index(start)
         idx_e = dates.index(end)

         for i in range(idx_s,idx_e):
              d = dates[i]
              cnt = countMap.get(d)
              if cnt:
                   cnt += 1
              else:
                   cnt = 1

              countMap[d] = cnt
    
    for d in dates:
         print(d," ",countMap[d])

# find_closese_sum(numbers, targets)

