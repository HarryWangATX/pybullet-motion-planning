import sys


def main():
    directory_name = 'hard_data/'

    print('[', end='')
    for i in range(3, 242):
        filename = f"run_{i + 1}.txt"

        f = open(directory_name + filename, 'r')

        time = f.readline().strip()
        if i < 249:
            print(str(time))
        else:
            print(str(time))
    print(']')


if __name__ == "__main__":
    main()
