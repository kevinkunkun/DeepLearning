function  res = data_collation(values, n_in, n_out, or_dim, scroll_window, num_samples)
    for i = 1:num_samples
        h1 = values(1+scroll_window*(i-1): scroll_window*(i-1)+n_in,1:or_dim);
        res{i,1}= h1;
        h2 = values(scroll_window*(i-1)+n_in+1 : scroll_window*(i-1)+n_in+n_out,end);
        res{i,2} = h2;
      
    end
 end
