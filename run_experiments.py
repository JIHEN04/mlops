from model_pipeline import prepare_data, train_model, evaluate_model

x_train, x_test, y_train, y_test = prepare_data()

for n in [50, 100, 200]:
    print(f"\n=== n_estimators = {n} ===")
    model = train_model(x_train, y_train, n_estimators=n)
    evaluate_model(model, x_test, y_test)
