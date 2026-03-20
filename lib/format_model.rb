def format_model(config)
  if config['model'] == 'ensemble'
    models_summary = config['models'].each_with_index.map { |m, i|
      weight = config['weights']&.at(i)
      weight_str = weight ? " (weight: #{weight})" : ""
      "  #{i + 1}. #{m['model']}#{weight_str}"
    }.join("\n")
    "ensemble (#{config['n_folds']}-fold)\n#{models_summary}"
  else
    "#{config['model']} (#{config['n_folds']}-fold)"
  end
end
