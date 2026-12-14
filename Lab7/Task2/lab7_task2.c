
#include "mpi.h"
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char* argv[])
{
    int myrank, numprocs;
    int message[3] = { 0, 1, 2 };
    int data = 2002;
    int count, source, i, k;
    int* buf;
    int TAG = 0;
    MPI_Status status;

    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &myrank);
    MPI_Comm_size(MPI_COMM_WORLD, &numprocs);

    if (numprocs != 3) {
        if (myrank == 0) printf("Should be run on 3 processes\n");
        MPI_Finalize();
        return 0;
    }

    if (myrank == 0)
    {
        MPI_Send(&data, 1, MPI_INT, 2, TAG, MPI_COMM_WORLD);
    }
    else if (myrank == 1)
    {
        MPI_Send(message, 3, MPI_INT, 2, TAG, MPI_COMM_WORLD);
    }
    else
    {
        for (k = 0; k < 2; k++)                      
        {
            
            MPI_Probe(MPI_ANY_SOURCE, TAG, MPI_COMM_WORLD, &status);
            source = status.MPI_SOURCE;              
            MPI_Get_count(&status, MPI_INT, &count); 

            buf = (int*)malloc(count * sizeof(int));
            MPI_Recv(buf, count, MPI_INT, source, TAG, MPI_COMM_WORLD, &status);

            printf("received from process %d (%d element(s)):", source, count);
            for (i = 0; i < count; i++)
                printf(" %d", buf[i]);
            printf("\n");
            free(buf);
        }
    }

    MPI_Finalize();
    return 0;
}