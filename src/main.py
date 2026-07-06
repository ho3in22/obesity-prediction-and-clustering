from preprocessing import (
    load_data,
    preprocess_data,
)

from visualization import plot_all

from classification import run_classification

from clustering import run_clustering


def main():

    data = load_data()

    plot_all(data)

    processed_data = preprocess_data(data)

    run_classification(processed_data)

    run_clustering(processed_data)


if __name__ == "__main__":
    main()