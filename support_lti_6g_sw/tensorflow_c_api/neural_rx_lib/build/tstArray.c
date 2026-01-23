#include <stdio.h>

#define X 3
#define Y 2
#define Z 2

int main()
{
  int arr[X][Y][Z];
  int value = 0, idx;
  int *pArr = &(arr[0][0][0]);
  for(int d0=0; d0<X; d0++) {
    for(int d1=0; d1<Y; d1++) {
      for(int d2=0; d2<Z; d2++) {
          arr[d0][d1][d2] = value;
          value++;
          idx = d0*Y*Z + d1*Z + d2;
          printf("%d %d\n", idx, pArr[idx]);
      }    
    }  
  }
  printf("\n");
  printf("Hello World!\n");
  return 0;
}