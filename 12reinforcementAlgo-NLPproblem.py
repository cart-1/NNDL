import numpy as np

s=["hi","bye","thanks"]
a=["hello","goodbye","welcome"]
Q=np.zeros((3,3))

for i in range(3):
    Q[i,i]=1

u=input("Enter: ")

if u in s:
    print("Bot:",a[np.argmax(Q[s.index(u)])])
else:
    print("Unknown")