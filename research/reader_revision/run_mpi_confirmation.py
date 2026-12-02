from threadpoolctl import threadpool_limits

from research.reader_revision.confirm_mpi import confirm


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        confirm()
