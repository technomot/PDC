
#include "mpi.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char* argv[])
{
    int  data;                 
    int  recv_data;            
    int* buffer;              
    int  buffsize;             
    int  myrank, numprocs;
    MPI_Status status;
    int  TAG = 0;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

    if (numprocs < 2) {
        if (myrank == 0) printf("Should be run on at least 2 processes\n");
        MPI_Finalize();
        return 0;
    }

    if (myrank == 0)
    {
        data = 10;

       
        buffsize = sizeof(int) + MPI_BSEND_OVERHEAD;
        buffer = (int*)malloc(buffsize);

        MPI_Buffer_attach(buffer, buffsize);                 
        MPI_Bsend(&data, 1, MPI_INT, 1, TAG, MPI_COMM_WORLD); 
        printf("process 0 sent: %d\n", data);
        MPI_Buffer_detach(&buffer, &buffsize);               
        free(buffer);                                        
    }
    else if (myrank == 1)
    {
        MPI_Recv(&recv_data, 1, MPI_INT, 0, TAG, MPI_COMM_WORLD, &status);
        printf("received: %i\n", recv_data);
    }

    MPI_Finalize();
    return 0;
}