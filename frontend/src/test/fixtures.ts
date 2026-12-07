import { CLASS_NAMES, type Experiment, type Metrics, type ModelId, type Prediction } from '../types'

export function prediction(model: ModelId = 'mobilenet_v2'): Prediction {
  return { model_id: model, predicted_class: 'plastic', class_index: 4, confidence: .9,
    probabilities: { cardboard: .02, glass: .02, metal: .02, paper: .02, plastic: .9, trash: .02 },
    sorting_recommendation: 'Check your local plastics collection rules.',
    disclaimer: 'Local recycling rules vary. Predictions do not guarantee recyclability.', inference_duration_ms: 12.34 }
}
export function metrics(accuracy: number): Metrics {
  return { sample_count: 6, accuracy, macro_precision: .75, macro_recall: .7, macro_f1: .72,
    weighted_precision: .76, weighted_recall: .73, weighted_f1: .74, sparse_categorical_crossentropy: .4,
    per_class: Object.fromEntries(CLASS_NAMES.map(name => [name, { precision: .75, recall: .7, 'f1-score': .72, support: 1 }])) as Metrics['per_class'],
    confusion_matrix: CLASS_NAMES.map((_, i) => CLASS_NAMES.map((_, j) => i === j ? 1 : 0)),
    normalized_confusion_matrix: CLASS_NAMES.map((_, i) => CLASS_NAMES.map((_, j) => i === j ? 1 : 0)),
    latency: { mean_ms: 20, median_ms: 19, p95_ms: 22 } }
}
export function experiment(model: ModelId): Experiment {
  return { model_id: model, parameters: 1200, checkpoint_size_bytes: 1024 ** 2, training_duration_seconds: 90, training_batch_size: model === 'resnet50' ? 16 : 32,
    training_samples: 6, validation_samples: 6, selected_stage: model !== 'custom_cnn' ? 'stage2' : 'training', best_epoch: 1,
    validation_accuracy: .7, validation_loss: .4, fine_tuning_start_epoch: model === 'resnet50' ? 3 : model === 'mobilenet_v2' ? 2 : null,
    stages: [{ stage: 'stage1', epochs_completed: 1, best_epoch: 1, trainable_parameters: 10 }],
    history: model === 'resnet50' ? [
      { epoch: 1, stage: 'stage1', stage_epoch: 1, accuracy: .5, val_accuracy: .6, loss: .8, val_loss: .7, learning_rate: .001 },
      { epoch: 2, stage: 'stage1', stage_epoch: 2, accuracy: .6, val_accuracy: .65, loss: .6, val_loss: .6, learning_rate: .001 },
      { epoch: 3, stage: 'stage2', stage_epoch: 1, accuracy: .8, val_accuracy: .9, loss: .3, val_loss: .2, learning_rate: .00001 },
    ] : [{ epoch: 1, stage: 'stage1', stage_epoch: 1, accuracy: .5, val_accuracy: .6, loss: .8, val_loss: .7, learning_rate: .001 },
      { epoch: 2, stage: 'stage2', stage_epoch: 1, accuracy: .7, val_accuracy: .75, loss: .5, val_loss: .4, learning_rate: .00001 }] }
}
